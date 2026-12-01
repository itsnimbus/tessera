use super::Tree;
use tessera_lower::module::Target;

pub(super) fn reader<'a>(
    tree: &'a Tree,
    rule: &'a str,
    rows: usize,
) -> impl Fn(&str) -> Option<usize> + 'a {
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    move |key| tree.knobs.at(rule, key, &target)
}
