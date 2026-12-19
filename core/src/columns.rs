//! Read the columns of a table that is given to an edit.

use arrow::array::{Array, Float64Array, LargeListArray, UInt64Array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field};
use std::sync::Arc;

use crate::problems::Problems;
use crate::table::Table;

/// Read a column of whole numbers that are not negative from a table
/// given to an edit, which is named `of` in the problems. Returns `None` if the table has no such column, or the column
/// cannot be read, which is reported unless the column is `optional`.
pub(crate) fn whole_numbers(
    table: &Table,
    name: &str,
    of: &'static str,
    optional: bool,
    problems: &mut Problems,
) -> Option<Vec<Option<u64>>> {
    let Ok(index) = table.schema().index_of(name) else {
        if !optional {
            problems.whole(Some(of), format!("no '{name}' column"));
        }
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    if *data_type == DataType::Null {
        // a column with nothing in it has no type of its own
        return Some(vec![None; table.num_rows()]);
    }
    if !data_type.is_integer() {
        problems.whole(
            Some(of),
            format!("'{name}' must be whole numbers, found {data_type}"),
        );
        return None;
    }
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        let given = batch.column(index);
        // a number that does not fit, which is a negative one, comes out of the cast as null
        let column = cast(given, &DataType::UInt64).expect("whole numbers can be cast");
        let column = column
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("cast to unsigned");
        for (row, value) in column.iter().enumerate() {
            if value.is_none() && given.is_valid(row) {
                problems.row(of, &format!("a negative {name}"), values.len() as u64);
            }
            values.push(value);
        }
    }
    Some(values)
}

/// Read a column of lists of whole numbers that are not negative from a
/// table given to an edit, which is named `of` in the problems.
///
/// Returns `None` if the table has no such column or it cannot be read. A
/// row that is null, or has a null or negative number, is reported and is
/// `None` in the result.
pub(crate) fn whole_number_lists(
    table: &Table,
    name: &str,
    of: &'static str,
    problems: &mut Problems,
) -> Option<Vec<Option<Vec<u64>>>> {
    let Ok(index) = table.schema().index_of(name) else {
        problems.whole(Some(of), format!("no '{name}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    let item = match data_type {
        DataType::List(item) | DataType::LargeList(item) => Some(item.data_type()),
        _ => None,
    };
    if !item.is_some_and(DataType::is_integer) {
        problems.whole(
            Some(of),
            format!("'{name}' must be lists of whole numbers, found {data_type}"),
        );
        return None;
    }
    let wanted = DataType::LargeList(Arc::new(Field::new_list_field(DataType::UInt64, true)));
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        // a number that does not fit, which is a negative one, comes out of the cast as null
        let column = cast(batch.column(index), &wanted).expect("lists of whole numbers can be cast");
        let column = column
            .as_any()
            .downcast_ref::<LargeListArray>()
            .expect("cast to lists");
        for row in 0..column.len() {
            if column.is_null(row) {
                problems.row(of, &format!("a null list of {name}"), values.len() as u64);
                values.push(None);
                continue;
            }
            let list = column.value(row);
            let list = list
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("cast to unsigned");
            if list.null_count() > 0 {
                problems.row(
                    of,
                    &format!("a null or negative number in its {name}"),
                    values.len() as u64,
                );
                values.push(None);
            } else {
                values.push(Some(list.values().to_vec()));
            }
        }
    }
    Some(values)
}

/// Read a column of numbers from a table given to an edit, which is named
/// `of` in the problems. Returns `None` if the table has no such column or
/// it does not hold numbers, which is reported.
pub(crate) fn numbers(
    table: &Table,
    name: &str,
    of: &'static str,
    problems: &mut Problems,
) -> Option<Vec<Option<f64>>> {
    let Ok(index) = table.schema().index_of(name) else {
        problems.whole(Some(of), format!("no '{name}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    if *data_type == DataType::Null {
        // a column with nothing in it has no type of its own
        return Some(vec![None; table.num_rows()]);
    }
    if !(data_type.is_integer() || data_type.is_floating()) {
        problems.whole(Some(of), format!("'{name}' must be numbers, found {data_type}"));
        return None;
    }
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        let column = cast(batch.column(index), &DataType::Float64).expect("numbers can be cast");
        let column = column
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("cast to floats");
        values.extend(column.iter());
    }
    Some(values)
}

/// Read a column of lists of numbers from a table given to an edit, which
/// is named `of` in the problems.
///
/// Returns `None` if the table has no such column or it cannot be read. A
/// row that is null, or has a null in its list, is reported and is `None` in
/// the result.
pub(crate) fn number_lists(
    table: &Table,
    name: &str,
    of: &'static str,
    problems: &mut Problems,
) -> Option<Vec<Option<Vec<f64>>>> {
    let Ok(index) = table.schema().index_of(name) else {
        problems.whole(Some(of), format!("no '{name}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    let item = match data_type {
        DataType::List(item) | DataType::LargeList(item) => Some(item.data_type()),
        _ => None,
    };
    if !item.is_some_and(|item| item.is_integer() || item.is_floating()) {
        problems.whole(
            Some(of),
            format!("'{name}' must be lists of numbers, found {data_type}"),
        );
        return None;
    }
    let wanted = DataType::LargeList(Arc::new(Field::new_list_field(DataType::Float64, true)));
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        let column = cast(batch.column(index), &wanted).expect("lists of numbers can be cast");
        let column = column
            .as_any()
            .downcast_ref::<LargeListArray>()
            .expect("cast to lists");
        for row in 0..column.len() {
            let list = column.is_valid(row).then(|| column.value(row));
            let list = list.as_ref().map(|list| {
                list.as_any()
                    .downcast_ref::<Float64Array>()
                    .expect("cast to floats")
            });
            match list {
                Some(list) if list.null_count() == 0 => values.push(Some(list.values().to_vec())),
                _ => {
                    problems.row(
                        of,
                        &format!("a null in its {name}, or no list"),
                        values.len() as u64,
                    );
                    values.push(None);
                }
            }
        }
    }
    Some(values)
}

/// The id after the largest in use, or `None` if there is none left.
pub(crate) fn next_id<'a>(ids: impl Iterator<Item = &'a UInt64Array>) -> Option<u64> {
    let largest = ids.filter_map(|ids| ids.values().iter().copied().max()).max();
    largest.map_or(Some(0), |id| id.checked_add(1))
}
