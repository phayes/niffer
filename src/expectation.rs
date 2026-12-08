use super::{ScalarValue, Value, ValueShape};
use anyhow::{Result, bail, ensure};
use naga::{Expression, Literal, ScalarKind, TypeInner};
use wesl::syntax::{Expression as WExpression, ExpressionNode, UnaryOperator};

/// Rejects expectation expressions other than literals and data constructors.
pub(super) fn check_expression(expr: &ExpressionNode) -> Result<()> {
    // Naga checks types, conversions, and constant evaluation separately.
    match expr.node() {
        WExpression::Literal(_) => Ok(()),
        WExpression::Parenthesized(e) => check_expression(&e.expression),
        WExpression::Unary(e) if e.operator == UnaryOperator::Negation => {
            check_expression(&e.operand)
        }
        WExpression::FunctionCall(call) => {
            let name = call.ty.ident.to_string();
            let scalar = matches!(name.as_str(), "bool" | "i32" | "u32" | "f32");
            let vector = (2..=4).any(|n| {
                [
                    format!("vec{n}"),
                    format!("vec{n}f"),
                    format!("vec{n}i"),
                    format!("vec{n}u"),
                ]
                .contains(&name)
            });
            let matrix = (2..=4).any(|c| {
                (2..=4).any(|r| [format!("mat{c}x{r}"), format!("mat{c}x{r}f")].contains(&name))
            });
            let array = name == "array";
            ensure!(
                call.ty.path.is_none() && (scalar || vector || matrix || array),
                "@expects accepts only literals and scalar/vector/matrix/array constructors"
            );
            for argument in &call.arguments {
                check_expression(argument)?;
            }
            // Type template arguments are checked by Naga in the isolated
            // constant module, where user identifiers cannot resolve.
            Ok(())
        }
        _ => bail!(
            "@expects accepts only literals and constructors; use a boolean predicate for computed expectations"
        ),
    }
}

/// Rejects expressions other than a literal, optionally negated, such as `600u`,
/// `-1i`, `0.5f` or `true`.
pub(super) fn check_literal(expr: &ExpressionNode) -> Result<()> {
    match expr.node() {
        WExpression::Literal(_) => Ok(()),
        WExpression::Unary(e)
            if e.operator == UnaryOperator::Negation
                && matches!(e.operand.node(), WExpression::Literal(_)) =>
        {
            Ok(())
        }
        _ => bail!("the value must be a literal, such as `600u`"),
    }
}

/// Returns the supported result shape, a zero scalar of its type, and its WGSL name.
/// `types` is the arena of the module that `ty` comes from, used to look up an
/// array's element type. Returns an error for unsupported component types or
/// shapes.
pub(super) fn shape(
    types: &naga::UniqueArena<naga::Type>,
    ty: &TypeInner,
) -> Result<(ValueShape, ScalarValue, String)> {
    let scalar = |s: naga::Scalar| -> Result<(ScalarValue, &'static str)> {
        Ok(match (s.kind, s.width) {
            (ScalarKind::Bool, _) => (ScalarValue::Bool(false), "bool"),
            (ScalarKind::Sint, 4) => (ScalarValue::I32(0), "i32"),
            (ScalarKind::Uint, 4) => (ScalarValue::U32(0), "u32"),
            (ScalarKind::Float, 4) => (ScalarValue::F32(0.0), "f32"),
            _ => bail!("expected bool, i32, u32 or f32 components"),
        })
    };
    Ok(match *ty {
        TypeInner::Scalar(s) => {
            let (v, name) = scalar(s)?;
            (ValueShape::Scalar, v, name.into())
        }
        TypeInner::Vector { size, scalar: s } => {
            let (v, name) = scalar(s)?;
            (
                ValueShape::Vector(size as usize),
                v,
                format!("vec{}<{name}>", size as usize),
            )
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar: s,
        } if s == naga::Scalar::F32 => (
            ValueShape::Matrix {
                columns: columns as usize,
                rows: rows as usize,
            },
            ScalarValue::F32(0.0),
            format!("mat{}x{}<f32>", columns as usize, rows as usize),
        ),
        TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(length),
            ..
        } => {
            let TypeInner::Scalar(s) = types[base].inner else {
                bail!("expected an array of bool, i32, u32 or f32");
            };
            let (v, name) = scalar(s)?;
            (
                ValueShape::Array(length.get() as usize),
                v,
                format!("array<{name}, {length}>"),
            )
        }
        _ => bail!("expected bool, a scalar, a vector, an f32 matrix or an array of scalars"),
    })
}

/// Number of scalar components in a value of this shape.
pub(super) fn component_count(shape: &ValueShape) -> usize {
    match shape {
        ValueShape::Scalar => 1,
        ValueShape::Vector(n) | ValueShape::Array(n) => *n,
        ValueShape::Matrix { columns, rows } => columns * rows,
    }
}

/// Evaluates an expectation as `ty`, from the module whose type arena is
/// `types`, rejecting unsupported expressions or type mismatches.
pub(super) fn expected(
    types: &naga::UniqueArena<naga::Type>,
    ty: &TypeInner,
    expression: &ExpressionNode,
) -> Result<Value> {
    let (shape, _, type_name) = shape(types, ty)?;
    check_expression(expression)?;
    let source = format!("const expected: {type_name} = {expression};");
    let module = super::compile::parse(&source)?;
    super::compile::validate(&module)?;
    let constant = module.constants.iter().next().unwrap().1;
    let mut components = Vec::new();
    flatten(&module, constant.init, &mut components)?;
    ensure!(
        components.len() == component_count(&shape),
        "invalid expectation component count"
    );
    Ok(Value { shape, components })
}

fn flatten(
    module: &naga::Module,
    handle: naga::Handle<Expression>,
    values: &mut Vec<ScalarValue>,
) -> Result<()> {
    match &module.global_expressions[handle] {
        Expression::Literal(literal) => values.push(match *literal {
            Literal::Bool(v) => ScalarValue::Bool(v),
            Literal::I32(v) => ScalarValue::I32(v),
            Literal::U32(v) => ScalarValue::U32(v),
            Literal::F32(v) => ScalarValue::F32(v),
            _ => bail!("expectation was not materialized to a supported scalar type"),
        }),
        Expression::Compose { components, .. } => {
            for &component in components {
                flatten(module, component, values)?;
            }
        }
        Expression::Splat { size, value } => {
            for _ in 0..*size as usize {
                flatten(module, *value, values)?;
            }
        }
        Expression::ZeroValue(ty) => {
            let (shape, scalar, _) = shape(&module.types, &module.types[*ty].inner)?;
            values.extend(std::iter::repeat_n(scalar, component_count(&shape)));
        }
        Expression::Constant(c) => flatten(module, module.constants[*c].init, values)?,
        other => bail!("unsupported evaluated expectation: {other:?}"),
    }
    Ok(())
}
