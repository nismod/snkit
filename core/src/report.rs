//! Collect the problems found in a network, grouping rows with the same problem.

/// How many row numbers to list for one problem.
const EXAMPLES: usize = 5;

enum Entry {
    Text(String),
    Rows {
        table: &'static str,
        what: String,
        count: u64,
        rows: Vec<u64>,
    },
}

#[derive(Default)]
pub(crate) struct Report {
    entries: Vec<Entry>,
}

impl Report {
    /// Record a problem with a whole table or with the network.
    pub fn text(&mut self, message: String) {
        self.entries.push(Entry::Text(message));
    }

    /// Record a problem with one row. `what` completes "N rows ...", such as "with a null id".
    pub fn row(&mut self, table: &'static str, what: &str, row: u64) {
        for entry in &mut self.entries {
            if let Entry::Rows {
                table: t,
                what: w,
                count,
                rows,
            } = entry
            {
                if *t == table && w == what {
                    *count += 1;
                    if rows.len() < EXAMPLES {
                        rows.push(row);
                    }
                    return;
                }
            }
        }
        self.entries.push(Entry::Rows {
            table,
            what: what.to_string(),
            count: 1,
            rows: vec![row],
        });
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// One message for each problem, in the order the problems were first found.
    pub fn messages(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|entry| match entry {
                Entry::Text(message) => message.clone(),
                Entry::Rows {
                    table,
                    what,
                    count,
                    rows,
                } => {
                    let listed: Vec<String> = rows.iter().map(u64::to_string).collect();
                    let plural = if *count == 1 { "" } else { "s" };
                    let suffix = if *count as usize > rows.len() {
                        ", ..."
                    } else {
                        ""
                    };
                    let ids = listed.join(", ");
                    format!(
                        "{table}: {count} row{plural} {what} ({ids}{suffix})"
                    )
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_with_the_same_problem_are_grouped() {
        let mut report = Report::default();
        assert!(report.is_empty());
        report.row("edges", "with a null id", 3);
        report.text("nodes: no geometry column".into());
        for row in 10..17 {
            report.row("nodes", "with a null id", row);
        }
        assert_eq!(
            report.messages(),
            [
                "edges: 1 row with a null id (3)",
                "nodes: no geometry column",
                "nodes: 7 rows with a null id (10, 11, 12, 13, 14, ...)",
            ]
        );
    }
}
