//! The problems that stop tables from becoming a network, or an edit from being applied.
//!
//! Problems are kept as rows: the table, the number of the row, and what is
//! wrong with it. The messages of an error and the table of problems are both
//! read from those rows.

use std::fmt;
use std::sync::Arc;

use arrow::array::{ArrayRef, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::table::Table;

/// How many row numbers a message lists for one kind of problem.
const EXAMPLES: usize = 5;

/// One kind of problem in one table, with the rows that have it. `rows` is
/// `None` for a problem with a whole table or with the network.
#[derive(Debug, Clone, PartialEq)]
struct Kind {
    table: Option<&'static str>,
    what: String,
    rows: Option<Vec<u64>>,
}

/// Every problem found. This is the error of each operation that can refuse its input.
#[derive(Debug, Clone, PartialEq)]
pub struct Problems {
    heading: &'static str,
    kinds: Vec<Kind>,
}

impl Problems {
    /// No problems yet. `heading` says what could not be done, such as "the network is not strict".
    pub fn new(heading: &'static str) -> Self {
        Self {
            heading,
            kinds: Vec::new(),
        }
    }

    /// Record a problem with a whole table, or with the network if `table` is `None`.
    pub(crate) fn whole(&mut self, table: Option<&'static str>, what: impl Into<String>) {
        self.kinds.push(Kind {
            table,
            what: what.into(),
            rows: None,
        });
    }

    /// Record a problem with one row. `what` completes "a row with ...", such as "a null id".
    pub(crate) fn row(&mut self, table: &'static str, what: &str, row: u64) {
        let same = |kind: &&mut Kind| kind.rows.is_some() && kind.table == Some(table) && kind.what == what;
        if let Some(kind) = self.kinds.iter_mut().find(same) {
            kind.rows.as_mut().unwrap().push(row);
        } else {
            self.kinds.push(Kind {
                table: Some(table),
                what: what.to_string(),
                rows: Some(vec![row]),
            });
        }
    }

    /// These problems with the rows of each kind in order.
    pub(crate) fn sorted(mut self) -> Self {
        for kind in &mut self.kinds {
            if let Some(rows) = &mut kind.rows {
                rows.sort_unstable();
            }
        }
        self
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// One message for each kind of problem, in the order the kinds were
    /// first found, with a count and the first few rows.
    pub fn messages(&self) -> Vec<String> {
        self.kinds
            .iter()
            .map(|kind| match (&kind.rows, kind.table) {
                (None, None) => kind.what.clone(),
                (None, Some(table)) => format!("{table}: {}", kind.what),
                (Some(rows), table) => {
                    let table = table.unwrap_or("rows");
                    let listed: Vec<String> = rows.iter().take(EXAMPLES).map(u64::to_string).collect();
                    let plural = if rows.len() == 1 { "" } else { "s" };
                    let more = if rows.len() > EXAMPLES { ", ..." } else { "" };
                    let (count, what, listed) = (rows.len(), &kind.what, listed.join(", "));
                    format!("{table}: {count} row{plural} with {what} ({listed}{more})")
                }
            })
            .collect()
    }

    /// A table with a row for every problem: the `table` it is in, the number
    /// of the `row`, and the `problem`. A problem with a whole table has no
    /// row number, and a problem with the network has no table either.
    ///
    /// The problems of each table are together, in the order of their rows,
    /// with the problems of the whole table first.
    pub fn table(&self) -> Table {
        // (the place of the table among the tables, the row, the table, the problem)
        let mut found: Vec<(usize, Option<u64>, Option<&str>, &str)> = Vec::new();
        for kind in &self.kinds {
            let place = self.kinds.iter().position(|other| other.table == kind.table);
            let place = place.expect("the kind is among the kinds");
            match &kind.rows {
                None => found.push((place, None, kind.table, &kind.what)),
                Some(rows) => found.extend(
                    rows.iter()
                        .map(|row| (place, Some(*row), kind.table, kind.what.as_str())),
                ),
            }
        }
        found.sort_by_key(|(place, row, _, _)| (*place, *row));
        let schema = Arc::new(Schema::new(vec![
            Field::new("table", DataType::Utf8, true),
            Field::new("row", DataType::UInt64, true),
            Field::new("problem", DataType::Utf8, false),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter(found.iter().map(|problem| problem.2))),
            Arc::new(UInt64Array::from_iter(found.iter().map(|problem| problem.1))),
            Arc::new(StringArray::from_iter_values(
                found.iter().map(|problem| problem.3),
            )),
        ];
        let batch = RecordBatch::try_new(schema, columns).expect("the columns have one length");
        Table::from_batch(batch)
    }
}

impl fmt::Display for Problems {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:", self.heading)?;
        for message in self.messages() {
            write!(f, "\n- {message}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Problems {}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;

    fn found() -> Problems {
        let mut problems = Problems::new("the network is not strict");
        problems.row("edges", "a null id", 3);
        problems.whole(Some("nodes"), "no geometry column");
        for row in 10..17 {
            problems.row("nodes", "a null id", row);
        }
        problems.whole(
            None,
            "nodes and edges have different coordinate reference systems",
        );
        problems
    }

    #[test]
    fn messages_group_rows_with_the_same_problem() {
        assert!(Problems::new("nothing").is_empty());
        assert_eq!(
            found().to_string(),
            "the network is not strict:\n\
             - edges: 1 row with a null id (3)\n\
             - nodes: no geometry column\n\
             - nodes: 7 rows with a null id (10, 11, 12, 13, 14, ...)\n\
             - nodes and edges have different coordinate reference systems"
        );
    }

    #[test]
    fn the_table_has_a_row_for_every_problem() {
        let table = found().table();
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
        assert_eq!(Problems::new("nothing").table().num_rows(), 0);
    }
}
