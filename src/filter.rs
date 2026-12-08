use crate::TestId;

/// Selects tests by matching part of their names.
///
/// A test name combines its module path and function name, for example
/// `package::math::div::test_rounds_up`. Either `math::div` or `rounds_up`
/// selects this test.
///
/// - Patterns are case-sensitive substrings, not regular expressions.
/// - Any matching pattern selects the test; an empty list selects all tests.
/// - Configuration labels such as `workgroup_size=8` are excluded, so filters
///   cannot select individual configurations.
///
/// Use [`Self::strip_root`] to remove a leading module prefix before matching
/// and displaying names.
///
/// ```
/// use niffer::{Filter, TestFiles, TestId};
///
/// let id = TestId {
///     module: "package::math::div".into(),
///     function: "test_rounds_up".into(),
///     configuration: "invocation".into(),
/// };
/// let filter = Filter::new(vec!["math::div::".into()]).strip_root(TestFiles::ROOT);
/// assert!(filter.matches(&id));
/// assert_eq!(filter.name(&id), "math::div::test_rounds_up");
/// ```
#[derive(Clone, Debug, Default)]
pub struct Filter {
    patterns: Vec<String>,
    root: Option<String>,
}

impl Filter {
    /// Creates a filter matching any supplied substring. An empty list matches all tests.
    pub fn new(patterns: Vec<String>) -> Self {
        Self {
            patterns,
            root: None,
        }
    }

    /// Removes the prefix `root::` from names used for matching and display.
    /// Names without that prefix are unchanged.
    pub fn strip_root(mut self, root: impl Into<String>) -> Self {
        self.root = Some(root.into());
        self
    }

    /// Returns true when no patterns were supplied, so every test matches.
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Returns the module and function name used for matching, with any
    /// configured root prefix removed. Excludes the configuration label.
    pub fn name(&self, id: &TestId) -> String {
        let module = self
            .root
            .as_deref()
            .and_then(|root| id.module.strip_prefix(root)?.strip_prefix("::"))
            .unwrap_or(&id.module);
        format!("{module}::{}", id.function)
    }

    /// Returns true if the name from [`Self::name`] contains any pattern.
    /// Always returns true when the pattern list is empty.
    pub fn matches(&self, id: &TestId) -> bool {
        let name = self.name(id);
        self.is_empty() || self.patterns.iter().any(|p| name.contains(p.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_match_substrings_of_the_root_relative_name() {
        let id = TestId {
            module: "package::stats::online".into(),
            function: "test_mean".into(),
            configuration: "workgroup_size=1".into(),
        };
        let matches = |filters: &[&str]| {
            Filter::new(filters.iter().map(|f| f.to_string()).collect())
                .strip_root("package")
                .matches(&id)
        };
        assert!(matches(&[]));
        assert!(matches(&["stats::online"]));
        assert!(matches(&["stats::online::test_mean"]));
        assert!(matches(&["online::test_me"]));
        assert!(matches(&["hash", "test_mean"]));
        // Matching excludes both the removed root prefix and the configuration label.
        assert!(!matches(&["package::stats"]));
        assert!(!matches(&["workgroup_size"]));
        assert!(!matches(&["hash", "geom"]));
    }

    #[test]
    fn only_a_whole_leading_root_component_is_stripped() {
        let filter = Filter::new(Vec::new()).strip_root("tests");
        let name = |module: &str| {
            filter.name(&TestId {
                module: module.into(),
                function: "test_x".into(),
                configuration: String::new(),
            })
        };
        assert_eq!(name("tests::a"), "a::test_x");
        assert_eq!(name("testsuite::a"), "testsuite::a::test_x");
        assert_eq!(name("other::tests::a"), "other::tests::a::test_x");
        assert_eq!(
            Filter::default().name(&TestId {
                module: "tests::a".into(),
                function: "test_x".into(),
                configuration: String::new(),
            }),
            "tests::a::test_x"
        );
    }
}
