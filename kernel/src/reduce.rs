//! Attribute reduction for network edits, independent of topology and geometry.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, ListArray, UInt64Array};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use arrow::row::{RowConverter, Rows, SortField};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    First,
    Unanimous,
    Min,
    Max,
    Sum,
    Mean,
    List,
    Set,
}

impl Rule {
    fn parse(rule: &str) -> Result<Self, ArrowError> {
        match rule {
            "first" => Ok(Self::First),
            "unanimous" => Ok(Self::Unanimous),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "sum" => Ok(Self::Sum),
            "mean" => Ok(Self::Mean),
            "list" => Ok(Self::List),
            "set" => Ok(Self::Set),
            _ => Err(invalid(format!("unknown attribute reducer {rule:?}"))),
        }
    }
}

fn invalid(message: impl Into<String>) -> ArrowError {
    ArrowError::InvalidArgumentError(message.into())
}

struct Groups<'a> {
    ids: &'a [i64],
    first: UInt64Array,
    identity: bool,
}

impl<'a> Groups<'a> {
    fn new(ids: &'a [i64], count: usize) -> Result<Self, ArrowError> {
        if count > ids.len() {
            return Err(invalid("there cannot be more groups than rows"));
        }
        let mut first = vec![u64::MAX; count];
        for (row, &id) in ids.iter().enumerate() {
            let group = usize::try_from(id)
                .ok()
                .and_then(|index| first.get_mut(index))
                .ok_or_else(|| invalid(format!("group id {id} is outside 0..{count}")))?;
            if *group == u64::MAX {
                *group = row as u64;
            }
        }
        if first.contains(&u64::MAX) {
            return Err(invalid("every group must have at least one row"));
        }
        let identity = count == ids.len() && ids.iter().copied().eq(0..count as i64);
        Ok(Self {
            ids,
            first: UInt64Array::from(first),
            identity,
        })
    }

    fn count(&self) -> usize {
        self.first.len()
    }
}

/// Collapse rows into contiguous groups. Callers project out IDs and geometry
/// before applying attribute rules. The default is the first non-null value
/// in each group. Numerical reducers omit nulls and NaNs. Integer sums use
/// 64-bit output, floating-point sums and means use 64-bit floats, and
/// list/set rules always return lists, including for singleton groups.
pub fn aggregate(
    batch: &RecordBatch,
    groups: &[i64],
    count: usize,
    rules: &BTreeMap<String, String>,
) -> Result<RecordBatch, ArrowError> {
    if groups.len() != batch.num_rows() {
        return Err(invalid("the group column must have one value per row"));
    }
    let groups = Groups::new(groups, count)?;
    let schema = batch.schema();
    for name in rules.keys() {
        if schema.index_of(name).is_err() {
            return Err(invalid(format!("no attribute column {name:?} to aggregate")));
        }
    }

    let mut fields = Vec::with_capacity(batch.num_columns());
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (field, column) in schema.fields().iter().zip(batch.columns()) {
        let rule = rules
            .get(field.name())
            .map_or(Ok(Rule::First), |rule| Rule::parse(rule))?;
        let result = reduce_column(column, &groups, rule)
            .map_err(|error| invalid(format!("cannot aggregate column {:?}: {error}", field.name())))?;
        // Always permit null outputs, including when a float group contained
        // only NaNs or the unanimous rule found conflicting values. This also
        // keeps output schemas consistent across separately reduced batches.
        fields.push(
            field
                .as_ref()
                .clone()
                .with_data_type(result.data_type().clone())
                .with_nullable(true),
        );
        columns.push(result);
    }
    let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    RecordBatch::try_new_with_options(schema, columns, &RecordBatchOptions::new().with_row_count(Some(count)))
}

fn reduce_column(column: &ArrayRef, groups: &Groups<'_>, rule: Rule) -> Result<ArrayRef, ArrowError> {
    match rule {
        Rule::First => first(column, groups),
        Rule::Unanimous => unanimous(column, groups),
        Rule::Min | Rule::Max | Rule::Sum | Rule::Mean => numeric(column, groups, rule),
        Rule::List | Rule::Set => collect(column, groups, rule == Rule::Set),
    }
}

fn first(column: &ArrayRef, groups: &Groups<'_>) -> Result<ArrayRef, ArrowError> {
    if groups.identity {
        return Ok(Arc::clone(column));
    }
    let Some(nulls) = column.logical_nulls() else {
        return take(column, &groups.first, None);
    };
    let mut first = vec![None; groups.count()];
    for (row, &group) in groups.ids.iter().enumerate() {
        if nulls.is_valid(row) {
            first[group as usize].get_or_insert(row as u64);
        }
    }
    take(column, &UInt64Array::from(first), None)
}

fn value_type(data_type: &DataType) -> &DataType {
    if let DataType::Dictionary(_, values) = data_type {
        values.as_ref()
    } else {
        data_type
    }
}

fn rows(column: &ArrayRef) -> Result<Rows, ArrowError> {
    let data_type = value_type(column.data_type());
    let comparable = if matches!(data_type, DataType::Float16 | DataType::Float32 | DataType::Float64) {
        // All NaNs represent the same value for set/unanimous; positive and
        // negative zero also represent the same value.
        let float = cast(column, &DataType::Float64)?;
        let float = float.as_any().downcast_ref::<Float64Array>().unwrap();
        Arc::new(Float64Array::from_iter(float.iter().map(|value| {
            value.map(|value| {
                if value == 0.0 {
                    0.0
                } else if value.is_nan() {
                    f64::NAN
                } else {
                    value
                }
            })
        }))) as ArrayRef
    } else {
        Arc::clone(column)
    };
    RowConverter::new(vec![SortField::new(comparable.data_type().clone())])?.convert_columns(&[comparable])
}

fn unanimous(column: &ArrayRef, groups: &Groups<'_>) -> Result<ArrayRef, ArrowError> {
    if groups.identity {
        return Ok(Arc::clone(column));
    }
    let rows = rows(column)?;
    let mut keep = groups.first.iter().collect::<Vec<_>>();
    for (row, &group) in groups.ids.iter().enumerate() {
        let first = &mut keep[group as usize];
        if first.is_some_and(|first| rows.row(first as usize) != rows.row(row)) {
            *first = None;
        }
    }
    take(column, &UInt64Array::from(keep), None)
}

fn numeric(column: &ArrayRef, groups: &Groups<'_>, rule: Rule) -> Result<ArrayRef, ArrowError> {
    match value_type(column.data_type()) {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            let values = cast(column, &DataType::Int64)?;
            let values = values.as_any().downcast_ref::<Int64Array>().unwrap();
            integer(column, values.iter(), groups, rule, false)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            let values = cast(column, &DataType::UInt64)?;
            let values = values.as_any().downcast_ref::<UInt64Array>().unwrap();
            integer(column, values.iter(), groups, rule, true)
        }
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            let values = cast(column, &DataType::Float64)?;
            let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
            let values = values.iter().map(|value| value.filter(|value| !value.is_nan()));
            if matches!(rule, Rule::Min | Rule::Max) {
                return extreme(column, values, groups, rule);
            }
            let (sums, counts) = totals(values, groups, |value| value);
            Ok(Arc::new(Float64Array::from_iter(sums.into_iter().zip(counts).map(
                |(sum, count)| (count != 0).then(|| if rule == Rule::Mean { sum / count as f64 } else { sum }),
            ))))
        }
        _ if matches!(rule, Rule::Min | Rule::Max) => ordered(column, groups, rule),
        other => Err(invalid(format!("numeric reduction is unsupported for {other}"))),
    }
}

fn ordered(column: &ArrayRef, groups: &Groups<'_>, rule: Rule) -> Result<ArrayRef, ArrowError> {
    let rows = rows(column)?;
    let nulls = column.logical_nulls();
    let values = (0..column.len()).map(|row| {
        nulls
            .as_ref()
            .is_none_or(|nulls| nulls.is_valid(row))
            .then(|| rows.row(row))
    });
    extreme(column, values, groups, rule)
}

fn integer<T: Copy + Ord + Into<i128>>(
    column: &ArrayRef,
    values: impl Iterator<Item = Option<T>>,
    groups: &Groups<'_>,
    rule: Rule,
    unsigned: bool,
) -> Result<ArrayRef, ArrowError> {
    match rule {
        Rule::Min | Rule::Max => extreme(column, values, groups, rule),
        Rule::Sum | Rule::Mean => {
            // A wide accumulator preserves exact sums, including after
            // cancelling intermediate values outside the output's range.
            let (sums, counts) = totals(values, groups, Into::into);
            if rule == Rule::Mean {
                return Ok(Arc::new(Float64Array::from_iter(
                    sums.into_iter()
                        .zip(counts)
                        .map(|(sum, count)| (count != 0).then(|| sum as f64 / count as f64)),
                )));
            }
            if unsigned {
                Ok(Arc::new(UInt64Array::from(integer_sums(sums, counts)?)))
            } else {
                Ok(Arc::new(Int64Array::from(integer_sums(sums, counts)?)))
            }
        }
        _ => unreachable!("only numeric reducers reach integer reduction"),
    }
}

fn integer_sums<T: TryFrom<i128>>(sums: Vec<i128>, counts: Vec<usize>) -> Result<Vec<Option<T>>, ArrowError> {
    sums.into_iter()
        .zip(counts)
        .map(|(sum, count)| {
            (count != 0)
                .then(|| T::try_from(sum).map_err(|_| invalid("integer sum overflows its 64-bit output type")))
                .transpose()
        })
        .collect()
}

fn totals<T, A: Default + Copy + std::ops::AddAssign>(
    values: impl Iterator<Item = Option<T>>,
    groups: &Groups<'_>,
    convert: impl Fn(T) -> A,
) -> (Vec<A>, Vec<usize>) {
    let mut sums = vec![A::default(); groups.count()];
    let mut counts = vec![0; groups.count()];
    for (&group, value) in groups.ids.iter().zip(values) {
        if let Some(value) = value {
            sums[group as usize] += convert(value);
            counts[group as usize] += 1;
        }
    }
    (sums, counts)
}

fn extreme<T: PartialOrd + Copy>(
    column: &ArrayRef,
    values: impl Iterator<Item = Option<T>>,
    groups: &Groups<'_>,
    rule: Rule,
) -> Result<ArrayRef, ArrowError> {
    let mut selected: Vec<Option<(u64, T)>> = vec![None; groups.count()];
    for (row, (&group, value)) in groups.ids.iter().zip(values).enumerate() {
        if let Some(value) = value {
            let best = &mut selected[group as usize];
            if best.is_none_or(|(_, best_value)| {
                if rule == Rule::Min {
                    value < best_value
                } else {
                    value > best_value
                }
            }) {
                *best = Some((row as u64, value));
            }
        }
    }
    take(
        column,
        &UInt64Array::from_iter(selected.into_iter().map(|row| row.map(|(row, _)| row))),
        None,
    )
}

fn collect(column: &ArrayRef, groups: &Groups<'_>, unique: bool) -> Result<ArrayRef, ArrowError> {
    let rows = unique.then(|| rows(column)).transpose()?;
    let mut seen = HashSet::new();
    let mut counts = vec![0usize; groups.count()];
    let mut selected = Vec::with_capacity(column.len());
    for (row, &group) in groups.ids.iter().enumerate() {
        if rows.as_ref().is_none_or(|rows| seen.insert((group, rows.row(row)))) {
            counts[group as usize] += 1;
            selected.push(row);
        }
    }

    let mut offsets = vec![0i32; groups.count() + 1];
    let mut end = 0usize;
    for (count, offset) in counts.into_iter().zip(&mut offsets[1..]) {
        end += count;
        *offset = i32::try_from(end).map_err(|_| invalid("aggregated list exceeds the Arrow List size limit"))?;
    }
    let mut next = offsets[..groups.count()].to_vec();
    let mut ordered = vec![0u64; selected.len()];
    for row in selected {
        let index = &mut next[groups.ids[row] as usize];
        ordered[*index as usize] = row as u64;
        *index += 1;
    }
    let values = take(column, &UInt64Array::from(ordered), None)?;
    let field = Arc::new(Field::new_list_field(column.data_type().clone(), true));
    Ok(Arc::new(ListArray::try_new(
        field,
        OffsetBuffer::new(offsets.into()),
        values,
        None,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{cast::AsArray, StringArray};
    use arrow::datatypes::UInt8Type;

    fn reduce(column: ArrayRef, groups: &[i64], count: usize, rule: &str) -> ArrayRef {
        let batch = RecordBatch::try_from_iter([("value", column)]).unwrap();
        let rules = BTreeMap::from([("value".to_string(), rule.to_string())]);
        Arc::clone(aggregate(&batch, groups, count, &rules).unwrap().column(0))
    }

    #[test]
    fn first_skips_nulls_and_preserves_values_and_types() {
        let column = Arc::new(StringArray::from(vec![None, Some("road"), Some("rail"), None]));
        let result = reduce(column, &[0, 0, 0, 1], 2, "first");
        assert_eq!(*result.as_string::<i32>(), StringArray::from(vec![Some("road"), None]));
    }

    #[test]
    fn dictionary_values_are_preserved_by_first() {
        use arrow::array::DictionaryArray;

        let keys = vec![Some(0), Some(1), None];
        let values = StringArray::from(vec![None, Some("road")]);
        let dictionary = DictionaryArray::<UInt8Type>::new(keys.into(), Arc::new(values));
        let result = reduce(Arc::new(dictionary), &[0, 0, 1], 2, "first");
        let result = result.as_dictionary::<UInt8Type>();
        assert_eq!(result.keys().iter().collect::<Vec<_>>(), vec![Some(1), None]);
    }

    #[test]
    fn arithmetic_skips_null_nan_and_keeps_all_missing_null() {
        let values = Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            Some(5.0),
            None,
            Some(3.0),
            Some(f64::NAN),
            None,
        ]));
        for (rule, expected) in [("sum", 8.0), ("mean", 4.0), ("min", 3.0), ("max", 5.0)] {
            let result = reduce(values.clone(), &[0, 0, 0, 0, 1, 2], 3, rule);
            assert_eq!(
                *result.as_any().downcast_ref::<Float64Array>().unwrap(),
                Float64Array::from(vec![Some(expected), None, None])
            );
        }
    }

    #[test]
    fn min_max_are_reproducible_for_strings() {
        let values = Arc::new(StringArray::from(vec![Some("road"), Some("rail"), None, None]));
        for (rule, expected) in [("min", "rail"), ("max", "road")] {
            let result = reduce(values.clone(), &[0, 0, 0, 1], 2, rule);
            assert_eq!(
                *result.as_string::<i32>(),
                StringArray::from(vec![Some(expected), None])
            );
        }
    }

    #[test]
    fn integer_sums_widen_and_reject_overflow() {
        let column = Arc::new(arrow::array::Int32Array::from(vec![i32::MAX, 1, 2]));
        let result = reduce(column, &[0, 0, 1], 2, "sum");
        assert_eq!(
            *result.as_any().downcast_ref::<Int64Array>().unwrap(),
            Int64Array::from(vec![i32::MAX as i64 + 1, 2])
        );
        let column = Arc::new(Int64Array::from(vec![i64::MAX, 1]));
        let batch = RecordBatch::try_from_iter([("value", column as ArrayRef)]).unwrap();
        let rules = BTreeMap::from([("value".to_string(), "sum".to_string())]);
        assert!(aggregate(&batch, &[0, 0], 1, &rules)
            .unwrap_err()
            .to_string()
            .contains("overflows"));
    }

    #[test]
    fn lists_and_sets_keep_the_same_type_for_singletons() {
        let column = Arc::new(StringArray::from(vec![Some("a"), Some("c"), Some("a"), None, None]));
        for (rule, expected) in [
            ("list", vec![Some("a"), Some("a"), None, None]),
            ("set", vec![Some("a"), None]),
        ] {
            let result = reduce(column.clone(), &[0, 1, 0, 0, 0], 2, rule);
            let result = result.as_list::<i32>();
            assert_eq!(result.value(0).as_string::<i32>().iter().collect::<Vec<_>>(), expected);
            assert_eq!(
                result.value(1).as_string::<i32>().iter().collect::<Vec<_>>(),
                vec![Some("c")]
            );
        }
    }

    #[test]
    fn unanimous_keeps_agreement_and_turns_conflicts_into_null() {
        let values = Arc::new(StringArray::from(vec![Some("a"), Some("a"), Some("b"), None, None]));
        let result = reduce(values, &[0, 0, 1, 1, 2], 3, "unanimous");
        assert_eq!(
            *result.as_string::<i32>(),
            StringArray::from(vec![Some("a"), None, None])
        );
    }

    #[test]
    fn attributes_are_optional() {
        let options = RecordBatchOptions::new().with_row_count(Some(3));
        let batch = RecordBatch::try_new_with_options(Arc::new(Schema::empty()), vec![], &options).unwrap();
        assert_eq!(
            aggregate(&batch, &[0, 0, 1], 2, &BTreeMap::new()).unwrap().num_rows(),
            2
        );
    }

    #[test]
    fn invalid_group_ids_and_reducers_are_reported() {
        let batch =
            RecordBatch::try_from_iter([("value", Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef)]).unwrap();
        let empty = BTreeMap::new();
        assert!(aggregate(&batch, &[0, 2], 2, &empty).is_err());
        assert!(aggregate(&batch, &[0, 0], 2, &empty).is_err());
        let bad_rule = BTreeMap::from([("value".to_string(), "bad_rule".to_string())]);
        let bad_column = BTreeMap::from([("missing".to_string(), "first".to_string())]);
        assert!(aggregate(&batch, &[0, 0], 1, &bad_rule).is_err());
        assert!(aggregate(&batch, &[0, 0], 1, &bad_column).is_err());
    }
}
