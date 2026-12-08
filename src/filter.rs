use crate::TestId;

/// Selects tests whose full names contain any of the supplied patterns.
///
/// Patterns match the module path and function name shown in reports, such as
/// `package::math::div::test_rounds_up`. Both `math::div` and `rounds_up`
/// match this name.
///
/// - Patterns are case-sensitive text, not regular expressions. The `package`
///   prefix is part of every CLI test name, so both `package` and `age` match
///   every CLI test. A pattern such as `::stats` matches `package::stats` as
///   well as `package::geom::stats`.
/// - Any matching pattern selects the test; an empty list selects all tests.
/// - Configuration labels such as `workgroup_size=8` are excluded, so filters
///   cannot select individual configurations.
///
/// This example matches the module path, but not the configuration label:
///
/// ```
/// use niffer::{Filter, TestId};
///
/// let id = TestId {
///     module: "package::math::div".into(),
///     function: "test_rounds_up".into(),
///     configuration: "invocation".into(),
/// };
/// assert!(Filter::new(vec!["math::div::".into()]).matches(&id));
/// assert!(!Filter::new(vec!["invocation".into()]).matches(&id));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Filter {
    patterns: Vec<String>,
}

impl Filter {
    /// Creates a filter from case-sensitive substrings of full test names.
    /// A test matches if any substring matches. An empty list matches all tests.
    pub fn new(patterns: Vec<String>) -> Self {
        Self { patterns }
    }

    /// Returns `true` if the pattern list is empty. An empty filter matches all tests.
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Returns `true` if the full `module::function` name contains any pattern.
    /// Matching is case-sensitive and ignores `id.configuration`.
    /// An empty pattern list matches every test.
    pub fn matches(&self, id: &TestId) -> bool {
        let name = format!("{}::{}", id.module, id.function);
        self.is_empty() || self.patterns.iter().any(|p| name.contains(p.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_match_substrings_of_the_full_name() {
        let id = TestId {
            module: "package::stats::online".into(),
            function: "test_mean".into(),
            configuration: "workgroup_size=1".into(),
        };
        let matches = |filters: &[&str]| {
            Filter::new(filters.iter().map(|f| f.to_string()).collect()).matches(&id)
        };
        assert!(matches(&[]));
        assert!(matches(&["stats::online"]));
        assert!(matches(&["stats::online::test_mean"]));
        assert!(matches(&["online::test_me"]));
        assert!(matches(&["hash", "test_mean"]));
        // Patterns can match all or part of the `package` prefix.
        assert!(matches(&["package::stats"]));
        assert!(matches(&["package::stats::online::test_mean"]));
        assert!(matches(&["age"]));
        // A configuration label alone cannot select a test.
        assert!(!matches(&["workgroup_size"]));
        assert!(!matches(&["hash", "geom"]));
    }

    #[test]
    fn a_leading_separator_matches_any_module_level() {
        let id = |module: &str| TestId {
            module: module.into(),
            function: "test_x".into(),
            configuration: String::new(),
        };
        let filter = Filter::new(vec!["::stats".into()]);
        assert!(filter.matches(&id("package::stats")));
        assert!(filter.matches(&id("package::geom::stats")));
        assert!(!filter.matches(&id("package::statistics")));
        // The name `stats::test_x` has no `::` before `stats`.
        assert!(!filter.matches(&id("stats")));
    }
}
