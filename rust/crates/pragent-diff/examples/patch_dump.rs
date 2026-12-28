//! Temporary driver used to compare the patch helpers with the Python reference.

use pragent_diff::{
    HunkSelection, count_patch_lines, extract_hunk_lines_from_patch, omit_deletion_hunks,
    quote_diff_filename, should_skip_patch, split_diff_lines, to_hunk_only_patch,
};
use serde_json::{Map, Value, json};

fn main() {
    let patch = "@@ -1,4 +1,5 @@ def f():\n a\n-b\n+B\n+\n c\n d\n@@ -10,2 +10,2 @@\n-x\n+X\n y\n";
    let cases: Vec<(&str, &str, &str, &str, Option<&str>, bool)> = vec![
        ("right_all", "1", "5", "right", None, true),
        ("right_one", "2", "2", "right", None, true),
        ("left_all", "1", "4", "left", None, true),
        ("left_two", "3", "4", "left", None, true),
        ("unknown_side", "1", "3", "", None, true),
        ("mixed_lr", "1", "6", "right", Some("left"), true),
        ("mixed_rl", "1", "6", "left", Some("right"), true),
        ("mixed_narrow", "3", "4", "right", Some("left"), true),
        ("keep_trailing", "1", "5", "right", None, false),
        ("second_hunk", "10", "11", "right", None, true),
        ("bad_range", "x", "y", "right", None, true),
        ("out_of_range", "100", "200", "right", None, true),
    ];
    let mut out = Map::new();
    let mut extract = Map::new();
    for (name, line_start, line_end, side, start_side, remove) in cases {
        let mut selection = HunkSelection::new("a.py", line_start, line_end, side);
        if let Some(start_side) = start_side {
            selection = selection.starting_on(start_side);
        }
        if !remove {
            selection = selection.keep_trailing_chars();
        }
        let (rendered, selected) = extract_hunk_lines_from_patch(patch, &selection);
        extract.insert(name.to_owned(), json!([rendered, selected]));
    }
    out.insert("extract".to_owned(), Value::Object(extract));

    out.insert(
        "quote".to_owned(),
        json!(["a.py", "with space.py", "tab\there.py", "del\u{7f}.py", "line\u{2028}sep", "emoji\u{1f600}", "bsp\u{8}.py", "quote'file"]
            .iter()
            .map(|name| quote_diff_filename(name))
            .collect::<Vec<_>>()),
    );
    out.insert(
        "count".to_owned(),
        json!(["+one\n-two\n three", "@@ -1 +1 @@\n-a\n+b", ""]
            .iter()
            .map(|patch| {
                let (plus, minus) = count_patch_lines(patch);
                vec![plus, minus]
            })
            .collect::<Vec<_>>()),
    );
    out.insert(
        "hunk_only".to_owned(),
        json!(["--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y", "no hunk", ""]
            .iter()
            .map(|patch| to_hunk_only_patch(patch).to_owned())
            .collect::<Vec<_>>()),
    );
    out.insert(
        "split".to_owned(),
        json!(["a\nb", "a\nb\n", "", "\n", "a\r\nb\r\n"]
            .iter()
            .map(|text| split_diff_lines(text))
            .collect::<Vec<_>>()),
    );
    let skip = vec![".md".to_owned(), ".txt".to_owned()];
    out.insert(
        "skip".to_owned(),
        json!(["docs/guide.md", "x.MD", "a.py", ""]
            .iter()
            .map(|name| should_skip_patch(name, &skip))
            .collect::<Vec<_>>()),
    );
    out.insert(
        "omit".to_owned(),
        json!([
            "@@ -1,2 +1,1 @@\n-a\n-b\n c\n",
            "@@ -1,1 +1,2 @@\n-a\n+b\n+c\n",
            "@@ -1,1 +1,1 @@\n-a\n+a\n"
        ]
        .iter()
        .map(|patch| omit_deletion_hunks(&split_diff_lines(patch)))
        .collect::<Vec<_>>()),
    );
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
