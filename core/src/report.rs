//! Collect the problems found in lines or in a network.
//!
//! A report gives the problems in two forms: a message for each kind of
//! problem, with a count and a few example rows, and a table with a row for
//! every problem found.

use std::sync::Arc;

use arrow::array::{ArrayRef, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::network::Table;

/// How many row numbers a message lists for one problem.
const EXAMPLES: usize = 5;

/// One kind of problem. `rows` is `None` for a problem with a whole table or
/// with the network, which has no row.
struct Entry {
    table: Option<&'static str>,
    what: String,
    count: u64,
    rows: Option<Vec<u64>>,
}

pub(crate) struct Report {
    entries: Vec<Entry>,
    /// Whether to keep the number of every row with a problem, or only the examples.
    every_row: bool,
}

impl Report {
    /// A report that keeps a few example rows for each problem, for messages.
    pub fn summary() -> Self {
        Self {
            entries: Vec::new(),
            every_row: false,
        }
    }

    /// A report that keeps every row with a problem, for the table of problems.
    pub fn every_row() -> Self {
        Self {
            entries: Vec::new(),
            every_row: true,
        }
    }

    /// Record a problem with a whole table, or with the network if `table` is `None`.
    pub fn whole(&mut self, table: Option<&'static str>, what: impl Into<String>) {
        self.entries.push(Entry {
            table,
            what: what.into(),
            count: 1,
            rows: None,
        });
    }

    /// Record a problem with one row. `what` completes "a row with ...", such as "a null id".
    pub fn row(&mut self, table: &'static str, what: &str, row: u64) {
        let found = self
            .entries
            .iter_mut()
            .find(|entry| entry.rows.is_some() && entry.table == Some(table) && entry.what == what);
        let entry = match found {
            Some(entry) => {
                entry.count += 1;
                entry
            }
            None => {
                self.entries.push(Entry {
                    table: Some(table),
                    what: what.to_string(),
                    count: 1,
                    rows: Some(Vec::new()),
                });
                self.entries.last_mut().unwrap()
            }
        };
        let rows = entry.rows.as_mut().unwrap();
        if self.every_row || rows.len() < EXAMPLES {
            rows.push(row);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// One message for each kind of problem, in the order the problems were first found.
    pub fn messages(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|entry| match (&entry.rows, entry.table) {
                (None, None) => entry.what.clone(),
                (None, Some(table)) => format!("{table}: {}", entry.what),
                (Some(rows), table) => {
                    let table = table.unwrap_or("rows");
                    let examples = &rows[..rows.len().min(EXAMPLES)];
                    let listed: Vec<String> = examples.iter().map(u64::to_string).collect();
                    let plural = if entry.count == 1 { "" } else { "s" };
                    let suffix = if entry.count as usize > examples.len() {
                        ", ..."
                    } else {
                        ""
                    };
                    let ids = listed.join(", ");
                    let (count, what) = (entry.count, &entry.what);
                    format!("{table}: {count} row{plural} with {what} ({ids}{suffix})")
                }
            })
            .collect()
    }

    /// A table with a row for every problem: the `table` it is in, the number
    /// of the `row`, and the `problem`. A problem with a whole table has no
    /// row number, and a problem with the network has no table either.
    pub fn table(&self) -> Table {
        let (mut tables, mut numbers, mut problems) = (Vec::new(), Vec::new(), Vec::new());
        for entry in &self.entries {
            match &entry.rows {
                None => {
                    tables.push(entry.table);
                    numbers.push(None);
                    problems.push(entry.what.as_str());
                }
                Some(rows) => {
                    for row in rows {
                        tables.push(entry.table);
                        numbers.push(Some(*row));
                        problems.push(entry.what.as_str());
                    }
                }
            }
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("table", DataType::Utf8, true),
            Field::new("row", DataType::UInt64, true),
            Field::new("problem", DataType::Utf8, false),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(tables)),
            Arc::new(UInt64Array::from(numbers)),
            Arc::new(StringArray::from(problems)),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns).expect("the columns have one length");
        Table::from_parts(schema, vec![batch], None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;

    fn fill(report: &mut Report) {
        report.row("edges", "a null id", 3);
        report.whole(Some("nodes"), "no geometry column");
        for row in 10..17 {
            report.row("nodes", "a null id", row);
        }
        report.whole(
            None,
            "nodes and edges have different coordinate reference systems",
        );
    }

    #[test]
    fn messages_group_rows_with_the_same_problem() {
        let mut report = Report::summary();
        assert!(report.is_empty());
        fill(&mut report);
        assert_eq!(
            report.messages(),
            [
                "edges: 1 row with a null id (3)",
                "nodes: no geometry column",
                "nodes: 7 rows with a null id (10, 11, 12, 13, 14, ...)",
                "nodes and edges have different coordinate reference systems",
            ]
        );
        // only the example rows are kept
        assert_eq!(report.table().num_rows(), 1 + 1 + 5 + 1);
    }

    #[test]
    fn the_table_has_a_row_for_every_problem() {
        let mut report = Report::every_row();
        fill(&mut report);
        assert_eq!(
            report.messages()[2],
            "nodes: 7 rows with a null id (10, 11, 12, 13, 14, ...)"
        );
        let table = report.table();
        assert_eq!(table.num_rows(), 10);
        let batch = &table.batches()[0];
        let tables = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let rows = batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
        let problems = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            (tables.value(0), rows.value(0), problems.value(0)),
            ("edges", 3, "a null id")
        );
        assert_eq!(
            (tables.value(1), rows.is_null(1), problems.value(1)),
            ("nodes", true, "no geometry column")
        );
        assert_eq!((tables.value(8), rows.value(8)), ("nodes", 16));
        assert!(tables.is_null(9) && rows.is_null(9));
        assert_eq!(Report::every_row().table().num_rows(), 0);
    }
}
