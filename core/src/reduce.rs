//! Reduce the attributes of features that merge into one.
//!
//! Each attribute column has a rule. Nulls follow one rule for every reducer:
//! a null is skipped, and a group with no values gives null, or an empty list
//! for `list` and `set`, or zero for `count`.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, ListArray, UInt64Array};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{cast, filter, interleave, is_not_null, take};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{RowConverter, SortField};

use crate::graph::At;
use crate::network::forget_pandas_types;
use crate::problems::Problems;

/// How the values of one column reduce to one value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Rule {
    First,
    Last,
    Min,
    Max,
    Sum,
    Mean,
    Count,
    Any,
    All,
    List,
    Set,
}

const NAMES: [(&str, Rule); 11] = [
    ("first", Rule::First),
    ("last", Rule::Last),
    ("min", Rule::Min),
    ("max", Rule::Max),
    ("sum", Rule::Sum),
    ("mean", Rule::Mean),
    ("count", Rule::Count),
    ("any", Rule::Any),
    ("all", Rule::All),
    ("list", Rule::List),
    ("set", Rule::Set),
];

fn is_text(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn list_field(data_type: &DataType) -> Arc<Field> {
    Arc::new(Field::new_list_field(data_type.clone(), true))
}

impl Rule {
    fn named(name: &str) -> Option<Rule> {
        NAMES
            .iter()
            .find(|(other, _)| *other == name)
            .map(|(_, rule)| *rule)
    }

    /// The field of a column once reduced, or what the rule needs if it cannot take the column.
    fn output(self, field: &Field) -> Result<Field, &'static str> {
        let data_type = field.data_type();
        let number = data_type.is_integer() || data_type.is_floating();
        let changed = |data_type: DataType, nullable: bool| Ok(Field::new(field.name(), data_type, nullable));
        match self {
            Rule::First | Rule::Last => Ok(field.clone()),
            Rule::Min | Rule::Max => {
                if data_type.is_primitive() || is_text(data_type) || *data_type == DataType::Boolean {
                    Ok(field.clone())
                } else {
                    Err("numbers, text, dates, times or true and false")
                }
            }
            Rule::Sum if number => Ok(field.clone()),
            Rule::Mean if number => changed(DataType::Float64, field.is_nullable()),
            Rule::Sum | Rule::Mean => Err("whole or floating-point numbers"),
            Rule::Count => changed(DataType::UInt64, false),
            Rule::Any | Rule::All => {
                if *data_type == DataType::Boolean {
                    Ok(field.clone())
                } else {
                    Err("true and false")
                }
            }
            Rule::List => changed(DataType::List(list_field(data_type)), false),
            Rule::Set => {
                if RowConverter::supports_fields(&[SortField::new(data_type.clone())]) {
                    changed(DataType::List(list_field(data_type)), false)
                } else {
                    Err("values that can be compared")
                }
            }
        }
    }

    /// A column as it is for features that do not merge: each value as the
    /// rule gives it for a group of one.
    fn alone(self, values: &ArrayRef) -> Result<ArrayRef, String> {
        Ok(match self {
            Rule::Mean => cast(values, &DataType::Float64).expect("numbers can be cast"),
            Rule::Count => Arc::new(UInt64Array::from_iter_values(
                (0..values.len()).map(|row| values.is_valid(row) as u64),
            )),
            Rule::List | Rule::Set => {
                let mut ends = Vec::with_capacity(values.len() + 1);
                ends.push(0);
                let mut count = 0;
                for row in 0..values.len() {
                    count += values.is_valid(row) as usize;
                    ends.push(count);
                }
                lists(&present(values), ends)?
            }
            _ => values.clone(),
        })
    }

    /// Reduce each group of `values`. Group `g` is the values from `ends[g]`
    /// up to `ends[g + 1]`.
    fn reduce(self, values: &ArrayRef, ends: &[usize]) -> Result<ArrayRef, Failed> {
        let groups = || ends.windows(2).map(|ends| ends[0]..ends[1]);
        let valid = |row: &usize| values.is_valid(*row);
        let picked = |rows: Vec<Option<u64>>| -> ArrayRef {
            take(values, &UInt64Array::from(rows), None).expect("the rows are those of the values")
        };
        Ok(match self {
            Rule::First => picked(
                groups()
                    .map(|mut rows| rows.find(valid).map(|r| r as u64))
                    .collect(),
            ),
            Rule::Last => picked(
                groups()
                    .map(|rows| rows.rev().find(valid).map(|r| r as u64))
                    .collect(),
            ),
            Rule::Min | Rule::Max => {
                let rows = sortable(values)?;
                let best = |group: std::ops::Range<usize>| {
                    let mut best: Option<usize> = None;
                    for row in group.filter(valid) {
                        let better = best.is_none_or(|best| {
                            if self == Rule::Min {
                                rows.row(row) < rows.row(best)
                            } else {
                                rows.row(row) > rows.row(best)
                            }
                        });
                        if better {
                            best = Some(row);
                        }
                    }
                    best.map(|row| row as u64)
                };
                picked(groups().map(best).collect())
            }
            Rule::Sum if values.data_type().is_integer() => {
                let data_type = values.data_type();
                let (lowest, highest) = range(data_type);
                let add = |get: &dyn Fn(usize) -> i128| -> Result<Vec<Option<i128>>, Failed> {
                    let mut sums = Vec::with_capacity(ends.len());
                    let mut over = Vec::new();
                    for (group, rows) in groups().enumerate() {
                        let mut sum: Option<i128> = None;
                        for row in rows.filter(valid) {
                            sum = Some(sum.unwrap_or(0) + get(row));
                        }
                        if sum.is_some_and(|sum| sum < lowest || sum > highest) {
                            over.push(group);
                        }
                        sums.push(sum);
                    }
                    if over.is_empty() {
                        Ok(sums)
                    } else {
                        Err(Failed::Groups("a sum that is too large for the type of", over))
                    }
                };
                let sums: ArrayRef = if data_type.is_unsigned_integer() {
                    let wide = cast(values, &DataType::UInt64).expect("whole numbers can be cast");
                    let wide = wide.as_any().downcast_ref::<UInt64Array>().expect("cast");
                    let sums = add(&|row| wide.value(row) as i128)?;
                    Arc::new(UInt64Array::from_iter(
                        sums.into_iter().map(|sum| sum.map(|sum| sum as u64)),
                    ))
                } else {
                    let wide = cast(values, &DataType::Int64).expect("whole numbers can be cast");
                    let wide = wide.as_any().downcast_ref::<Int64Array>().expect("cast");
                    let sums = add(&|row| wide.value(row) as i128)?;
                    Arc::new(Int64Array::from_iter(
                        sums.into_iter().map(|sum| sum.map(|sum| sum as i64)),
                    ))
                };
                cast(&sums, data_type).expect("the sums fit the type")
            }
            Rule::Sum | Rule::Mean => {
                let wide = cast(values, &DataType::Float64).expect("numbers can be cast");
                let wide = wide.as_any().downcast_ref::<Float64Array>().expect("cast");
                let reduced = groups().map(|rows| {
                    let (mut sum, mut count) = (0.0, 0usize);
                    for row in rows.filter(valid) {
                        sum += wide.value(row);
                        count += 1;
                    }
                    let divide = if self == Rule::Mean { count as f64 } else { 1.0 };
                    (count > 0).then_some(sum / divide)
                });
                let reduced: ArrayRef = Arc::new(Float64Array::from_iter(reduced));
                let wanted = if self == Rule::Mean {
                    &DataType::Float64
                } else {
                    values.data_type()
                };
                cast(&reduced, wanted).expect("numbers can be cast")
            }
            Rule::Count => Arc::new(UInt64Array::from_iter_values(
                groups().map(|rows| rows.filter(valid).count() as u64),
            )),
            Rule::Any | Rule::All => {
                let flags = values.as_any().downcast_ref::<BooleanArray>().expect("checked");
                let reduced = groups().map(|rows| {
                    let mut found = rows.filter(valid).map(|row| flags.value(row)).peekable();
                    found.peek()?;
                    Some(if self == Rule::Any {
                        found.any(|flag| flag)
                    } else {
                        found.all(|flag| flag)
                    })
                });
                Arc::new(BooleanArray::from_iter(reduced))
            }
            Rule::List => {
                let mut kept = Vec::with_capacity(ends.len());
                kept.push(0);
                let mut count = 0;
                for rows in groups() {
                    count += rows.filter(valid).count();
                    kept.push(count);
                }
                lists(&present(values), kept).map_err(Failed::Whole)?
            }
            Rule::Set => {
                let rows = sortable(values)?;
                let mut distinct: Vec<u64> = Vec::new();
                let mut kept = vec![0];
                for group in groups() {
                    let mut seen = HashSet::new();
                    for row in group.filter(valid) {
                        if seen.insert(rows.row(row)) {
                            distinct.push(row as u64);
                        }
                    }
                    kept.push(distinct.len());
                }
                let distinct = take(values, &UInt64Array::from(distinct), None);
                lists(&distinct.expect("the rows are those of the values"), kept).map_err(Failed::Whole)?
            }
        })
    }
}

/// Why a column could not be reduced.
enum Failed {
    /// What is wrong with the groups listed. The words are followed by the name of the column.
    Groups(&'static str, Vec<usize>),
    Whole(String),
}

/// The values of a column in a form that can be compared and hashed.
fn sortable(values: &ArrayRef) -> Result<arrow::row::Rows, Failed> {
    let converter = RowConverter::new(vec![SortField::new(values.data_type().clone())]);
    let rows = converter.and_then(|converter| converter.convert_columns(std::slice::from_ref(values)));
    rows.map_err(|error| Failed::Whole(error.to_string()))
}

/// The values that are not null.
fn present(values: &ArrayRef) -> ArrayRef {
    if values.null_count() == 0 {
        return values.clone();
    }
    let kept = is_not_null(values).expect("any array has validity");
    filter(values, &kept).expect("one flag for each value")
}

/// A list column: list `g` is the values from `ends[g]` up to `ends[g + 1]`.
fn lists(values: &ArrayRef, ends: Vec<usize>) -> Result<ArrayRef, String> {
    if values.len() > i32::MAX as usize {
        return Err("more than 2^31 values in the lists of a batch".to_string());
    }
    let offsets = OffsetBuffer::new(ends.into_iter().map(|end| end as i32).collect());
    let field = list_field(values.data_type());
    Ok(Arc::new(ListArray::new(field, offsets, values.clone(), None)))
}

/// The lowest and highest whole numbers of an integer type.
fn range(data_type: &DataType) -> (i128, i128) {
    match data_type {
        DataType::Int8 => (i8::MIN as i128, i8::MAX as i128),
        DataType::Int16 => (i16::MIN as i128, i16::MAX as i128),
        DataType::Int32 => (i32::MIN as i128, i32::MAX as i128),
        DataType::Int64 => (i64::MIN as i128, i64::MAX as i128),
        DataType::UInt8 => (0, u8::MAX as i128),
        DataType::UInt16 => (0, u16::MAX as i128),
        DataType::UInt32 => (0, u32::MAX as i128),
        _ => (0, u64::MAX as i128),
    }
}

/// The rule for each attribute column, and the schema of the attributes once reduced.
pub(crate) struct Plan {
    rules: Vec<Rule>,
    pub schema: SchemaRef,
}

/// Read the rules given by name for some columns. A column without a rule
/// keeps its first value. `table` is `nodes` or `edges`, for the messages.
pub(crate) fn plan(
    attributes: &SchemaRef,
    reducers: &[(String, String)],
    table: &str,
    problems: &mut Problems,
) -> Option<Plan> {
    const REDUCERS: Option<&str> = Some("reducers");
    let mut rules = vec![Rule::First; attributes.fields().len()];
    let mut fields: Vec<Arc<Field>> = attributes.fields().iter().cloned().collect();
    for (at, (column, name)) in reducers.iter().enumerate() {
        if reducers[..at].iter().any(|(earlier, _)| earlier == column) {
            problems.whole(REDUCERS, format!("'{column}' is given more than one rule"));
            continue;
        }
        let Ok(index) = attributes.index_of(column) else {
            problems.whole(
                REDUCERS,
                format!("'{column}' is not an attribute column of the {table}"),
            );
            continue;
        };
        let Some(rule) = Rule::named(name) else {
            let known: Vec<&str> = NAMES.iter().map(|(name, _)| *name).collect();
            problems.whole(
                REDUCERS,
                format!("'{name}' is not a rule: use one of {}", known.join(", ")),
            );
            continue;
        };
        match rule.output(attributes.field(index)) {
            Ok(field) => {
                rules[index] = rule;
                fields[index] = Arc::new(field);
            }
            Err(needs) => problems.whole(
                REDUCERS,
                format!(
                    "'{name}' needs {needs}, and '{column}' is {}",
                    attributes.field(index).data_type()
                ),
            ),
        }
    }
    let changed: Vec<&str> = fields
        .iter()
        .zip(attributes.fields())
        .filter(|(now, before)| now.data_type() != before.data_type())
        .map(|(now, _)| now.name().as_str())
        .collect();
    let metadata = forget_pandas_types(attributes.metadata(), &changed);
    let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
    problems.is_empty().then_some(Plan { rules, schema })
}

/// Where the rows of one batch of the result come from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Rows {
    /// A whole batch as it is, by its position.
    Whole(usize),
    /// Each row from its own source.
    Each(Vec<Source>),
}

impl Rows {
    fn len(&self, batches: &[&RecordBatch]) -> usize {
        match self {
            Rows::Whole(batch) => batches[*batch].num_rows(),
            Rows::Each(sources) => sources.len(),
        }
    }
}

/// Where a row of the result comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Source {
    /// A row that is kept as it is.
    Kept(At),
    /// The reduction of a group, by the position of the group.
    Merged(usize),
}

/// Build the attributes of a result.
///
/// `batches` are the attributes as they are. `groups` lists, for each group
/// that merges, where its rows are, in the order to reduce them. `result`
/// lists, for each batch of the result, where each row comes from.
///
/// A group that cannot be reduced is recorded as a problem with row
/// `rows[group]` of `table`, and `None` is returned.
pub(crate) fn apply(
    plan: &Plan,
    batches: &[&RecordBatch],
    groups: &[Vec<At>],
    result: &[Rows],
    (table, rows): (&'static str, &[u64]),
    problems: &mut Problems,
) -> Option<Vec<RecordBatch>> {
    let members: Vec<At> = groups.iter().flatten().copied().collect();
    let mut ends = Vec::with_capacity(groups.len() + 1);
    ends.push(0);
    for group in groups {
        ends.push(ends[ends.len() - 1] + group.len());
    }
    let merged = batches.len();
    let at = |source: &Source| match source {
        Source::Kept(at) => *at,
        Source::Merged(group) => (merged, *group),
    };

    let mut columns: Vec<Vec<ArrayRef>> = vec![Vec::new(); result.len()];
    for (index, rule) in plan.rules.iter().enumerate() {
        let name = plan.schema.field(index).name();
        let given: Vec<&dyn Array> = batches.iter().map(|batch| batch.column(index).as_ref()).collect();
        let reduced = if groups.is_empty() {
            Ok(arrow::array::new_empty_array(
                plan.schema.field(index).data_type(),
            ))
        } else {
            let values = interleave(&given, &members).expect("the rows are those of the batches");
            rule.reduce(&values, &ends)
        };
        let reduced = match reduced {
            Ok(reduced) => reduced,
            Err(Failed::Groups(what, found)) => {
                for group in found {
                    problems.row(table, &format!("{what} '{name}'"), rows[group]);
                }
                continue;
            }
            Err(Failed::Whole(message)) => {
                problems.whole(Some("reducers"), format!("'{name}' cannot be reduced: {message}"));
                continue;
            }
        };
        let alone: Result<Vec<ArrayRef>, String> = batches
            .iter()
            .map(|batch| rule.alone(batch.column(index)))
            .collect();
        let alone = match alone {
            Ok(alone) => alone,
            Err(message) => {
                problems.whole(Some("reducers"), format!("'{name}' cannot be reduced: {message}"));
                continue;
            }
        };
        let mut sources: Vec<&dyn Array> = alone.iter().map(|array| array.as_ref()).collect();
        sources.push(reduced.as_ref());
        for (batch, rows) in result.iter().enumerate() {
            columns[batch].push(match rows {
                // a whole batch as it was needs no copying
                Rows::Whole(given) => alone[*given].clone(),
                Rows::Each(each) => {
                    let indices: Vec<At> = each.iter().map(at).collect();
                    interleave(&sources, &indices).expect("the columns have one type")
                }
            });
        }
    }
    if !problems.is_empty() {
        return None;
    }
    let built = columns.into_iter().zip(result).map(|(columns, rows)| {
        let options = RecordBatchOptions::new().with_row_count(Some(rows.len(batches)));
        RecordBatch::try_new_with_options(plan.schema.clone(), columns, &options)
            .expect("the columns have the types of the plan")
    });
    Some(built.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int8Array, StringArray, UInt8Array};

    fn reduce(rule: &str, values: ArrayRef, ends: &[usize]) -> ArrayRef {
        let rule = Rule::named(rule).unwrap();
        let field = Field::new("a", values.data_type().clone(), true);
        let reduced = rule.reduce(&values, ends).ok().unwrap();
        assert_eq!(reduced.data_type(), rule.output(&field).unwrap().data_type());
        // a group of one reduces to what the value is alone
        let each: Vec<usize> = (0..=values.len()).collect();
        let alone = rule.alone(&values).unwrap();
        assert_eq!(&rule.reduce(&values, &each).ok().unwrap(), &alone);
        reduced
    }

    fn numbers() -> ArrayRef {
        Arc::new(Int8Array::from(vec![Some(3), None, Some(1), Some(3), None, None]))
    }

    #[test]
    fn nulls_are_skipped_and_a_group_without_values_is_null() {
        // groups: [3, null, 1, 3], [null, null], []
        let ends = [0, 4, 6, 6];
        let whole = |rule: &str| {
            let reduced = reduce(rule, numbers(), &ends);
            let reduced = cast(&reduced, &DataType::Float64).unwrap();
            let reduced = reduced.as_any().downcast_ref::<Float64Array>().unwrap();
            reduced.iter().collect::<Vec<_>>()
        };
        assert_eq!(whole("first"), [Some(3.), None, None]);
        assert_eq!(whole("last"), [Some(3.), None, None]);
        assert_eq!(whole("min"), [Some(1.), None, None]);
        assert_eq!(whole("max"), [Some(3.), None, None]);
        assert_eq!(whole("sum"), [Some(7.), None, None]);
        assert_eq!(whole("mean"), [Some(7. / 3.), None, None]);
        assert_eq!(whole("count"), [Some(3.), Some(0.), Some(0.)]);
        assert_eq!(reduce("sum", numbers(), &ends).data_type(), &DataType::Int8);

        let lengths = |rule: &str| {
            let reduced = reduce(rule, numbers(), &ends);
            let lists = reduced.as_any().downcast_ref::<ListArray>().unwrap().clone();
            assert_eq!(lists.null_count() + lists.values().null_count(), 0);
            (0..3).map(|group| lists.value_length(group)).collect::<Vec<_>>()
        };
        assert_eq!(lengths("list"), [3, 0, 0]);
        assert_eq!(lengths("set"), [2, 0, 0]);
    }

    #[test]
    fn text_and_flags_reduce() {
        let names: ArrayRef = Arc::new(StringArray::from(vec![Some("b"), Some("a"), None, Some("c")]));
        let first = reduce("min", names.clone(), &[0, 4]);
        assert_eq!(
            first.as_any().downcast_ref::<StringArray>().unwrap().value(0),
            "a"
        );
        let last = reduce("max", names, &[0, 4]);
        assert_eq!(last.as_any().downcast_ref::<StringArray>().unwrap().value(0), "c");

        let flags: ArrayRef = Arc::new(BooleanArray::from(vec![Some(true), None, Some(false), None]));
        let flag = |rule: &str| {
            let reduced = reduce(rule, flags.clone(), &[0, 3, 4, 4]);
            let reduced = reduced.as_any().downcast_ref::<BooleanArray>().unwrap();
            reduced.iter().collect::<Vec<_>>()
        };
        assert_eq!(flag("any"), [Some(true), None, None]);
        assert_eq!(flag("all"), [Some(false), None, None]);
    }

    #[test]
    fn a_sum_that_does_not_fit_is_reported() {
        let values: ArrayRef = Arc::new(Int8Array::from(vec![100, 100, 1, -100, -100]));
        let Err(Failed::Groups(_, groups)) = Rule::Sum.reduce(&values, &[0, 2, 3, 5]) else {
            panic!("the sums of the first and last groups do not fit");
        };
        assert_eq!(groups, [0, 2]);
        let bytes: ArrayRef = Arc::new(UInt8Array::from(vec![200, 55]));
        assert!(Rule::Sum.reduce(&bytes, &[0, 2]).is_ok());
    }

    #[test]
    fn rules_are_checked_against_the_columns() {
        let attributes = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("lanes", DataType::Int64, true),
        ]));
        let given = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
            let mut problems = Problems::new("refused");
            let plan = plan(&attributes, &pairs, "edges", &mut problems);
            (plan.map(|plan| plan.schema), problems.messages())
        };
        let (schema, messages) = given(&[("lanes", "mean"), ("name", "set")]);
        assert!(messages.is_empty());
        let schema = schema.unwrap();
        assert_eq!(schema.field(1).data_type(), &DataType::Float64);
        assert!(matches!(schema.field(0).data_type(), DataType::List(_)));

        let (schema, messages) = given(&[
            ("name", "sum"),
            ("speed", "max"),
            ("lanes", "middle"),
            ("lanes", "min"),
        ]);
        assert!(schema.is_none());
        assert_eq!(messages.len(), 4, "{messages:?}");
        assert!(messages[0].contains("'sum' needs whole or floating-point numbers"));
        assert!(messages[1].contains("'speed' is not an attribute column of the edges"));
        assert!(messages[2].contains("'middle' is not a rule"));
        assert!(messages[3].contains("more than one rule"));
    }
}
