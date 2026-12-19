//! Find a node or an edge by its id.
//!
//! A network holds a lookup from id to position for its nodes and for its
//! edges. Each is built the first time it is needed, and is shared by clones
//! of the network.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use arrow::array::UInt64Array;

/// Mix the bits of a number, so that numbers that differ a little differ throughout.
pub(crate) fn mix(mut number: u64) -> u64 {
    number = (number ^ (number >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    number = (number ^ (number >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    number ^ (number >> 31)
}

/// A hasher for ids, which mixes their bits and does no more.
#[derive(Default)]
pub(crate) struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut number = [0; 8];
            number[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_ne_bytes(number));
        }
    }

    fn write_u64(&mut self, number: u64) {
        self.0 = mix(self.0 ^ number);
    }

    fn write_usize(&mut self, number: usize) {
        self.write_u64(number as u64);
    }
}

/// A map keyed by ids or positions, with the cheap hasher.
pub(crate) type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

/// How many times the count of ids the largest id may be for the ids to be held as an array.
const DENSE: u64 = 4;

/// The position of each id among the rows of all the batches.
#[derive(Debug)]
pub(crate) enum Lookup {
    /// The position of id `i` is entry `i`, where ids are mostly used. An entry of `NONE` is no id.
    Dense(Vec<u32>),
    /// A map, where ids are far apart or there are too many rows for an array of `u32`.
    Sparse(IdMap<u64, usize>),
}

const NONE: u32 = u32::MAX;

impl Lookup {
    fn new<'a>(batches: impl Iterator<Item = &'a UInt64Array> + Clone) -> Self {
        let count: usize = batches.clone().map(|ids| ids.len()).sum();
        let ids = || batches.clone().flat_map(|ids| ids.values().iter().copied());
        let largest = ids().max().unwrap_or(0);
        if (count as u64) < NONE as u64 && largest < (count as u64).saturating_mul(DENSE) + 1024 {
            let mut positions = vec![NONE; largest as usize + 1];
            for (position, id) in ids().enumerate() {
                positions[id as usize] = position as u32;
            }
            Lookup::Dense(positions)
        } else {
            let mut positions = IdMap::with_capacity_and_hasher(count, Default::default());
            positions.extend(ids().enumerate().map(|(position, id)| (id, position)));
            Lookup::Sparse(positions)
        }
    }

    /// The position of the row with this id, if there is one.
    pub fn get(&self, id: u64) -> Option<usize> {
        match self {
            Lookup::Dense(positions) => {
                let position = *positions.get(usize::try_from(id).ok()?)?;
                (position != NONE).then_some(position as usize)
            }
            Lookup::Sparse(positions) => positions.get(&id).copied(),
        }
    }
}

/// The lookups of a network, each made when it is first asked for.
#[derive(Debug, Default)]
pub(crate) struct Index {
    nodes: OnceLock<Lookup>,
    edges: OnceLock<Lookup>,
}

impl Index {
    pub fn nodes<'a>(&self, ids: impl Iterator<Item = &'a UInt64Array> + Clone) -> &Lookup {
        self.nodes.get_or_init(|| Lookup::new(ids))
    }

    pub fn edges<'a>(&self, ids: impl Iterator<Item = &'a UInt64Array> + Clone) -> &Lookup {
        self.edges.get_or_init(|| Lookup::new(ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_found_whether_dense_or_sparse() {
        let dense = [UInt64Array::from(vec![5, 0, 3]), UInt64Array::from(vec![9])];
        let sparse = [
            UInt64Array::from(vec![5, 0]),
            UInt64Array::from(vec![u64::MAX, 1 << 40]),
        ];
        for (batches, is_dense) in [(&dense, true), (&sparse, false)] {
            let lookup = Lookup::new(batches.iter());
            assert_eq!(matches!(lookup, Lookup::Dense(_)), is_dense);
            let ids = batches.iter().flat_map(|ids| ids.values().iter().copied());
            for (position, id) in ids.enumerate() {
                assert_eq!(lookup.get(id), Some(position));
            }
            for missing in [1, 4, 10, 1 << 50, u64::MAX - 1] {
                assert_eq!(lookup.get(missing), None, "{missing}");
            }
        }
        let empty: [UInt64Array; 0] = [];
        assert_eq!(Lookup::new(empty.iter()).get(0), None);
    }
}
