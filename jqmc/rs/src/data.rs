// Copyright (C) 2024- Kosuke Nakano
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// * Redistributions of source code must retain the above copyright
//   notice, this list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer in
//   the documentation and/or other materials provided with the
//   distribution.
//
// * Neither the name of the copyright holder nor the names of its
//   contributors may be used to endorse or promote products derived
//   from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

//! Data structs mirror the jqmc pytree dataclasses and expose `from_py`
//! constructors.
//!
//! Each struct reads the Python dataclass fields by name. Large arrays are
//! taken as owned `ndarray` copies. Scalars and integer lists are copied too,
//! so the native structs do not borrow Python storage after construction.
//!
//! Periodic fields (`cell`) are read when `pbc_flag` is set; the periodic J1/J2
//! kernels then use the Williamson smooth periodic distance.

use numpy::ndarray::Array2;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;

/// 1:1 with `jqmc.structure.Structure_data` (the fields the value functions use).
pub struct StructureData {
    /// Cartesian atomic positions, shape `(N, 3)`, Bohr.
    pub positions: Array2<f64>,
    /// Atomic numbers `Z` per site (kept as f64 for arithmetic).
    pub atomic_numbers: Vec<f64>,
    pub pbc_flag: bool,
    /// Lattice matrix `(3, 3)` (rows are lattice vectors), only when periodic.
    pub cell: Option<Array2<f64>>,
}

/// Read a `(3, 3)` cell from a Python object via `np.asarray` (handles jax arrays).
fn read_cell(obj: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("asarray", (obj.getattr("cell")?,))?;
    let c: PyReadonlyArray2<f64> = arr.extract()?;
    Ok(c.as_array().to_owned())
}

impl StructureData {
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pbc_flag: bool = obj.getattr("pbc_flag")?.extract()?;
        // `positions` is an (N, 3) float64 ndarray.
        let positions_arr: PyReadonlyArray2<f64> = obj.getattr("positions")?.extract()?;
        let positions = positions_arr.as_array().to_owned();
        // `atomic_numbers` is a tuple/list of ints; widen to f64.
        let atomic_numbers: Vec<f64> = obj.getattr("atomic_numbers")?.extract()?;
        let cell = if pbc_flag {
            Some(read_cell(obj)?)
        } else {
            None
        };
        Ok(StructureData {
            positions,
            atomic_numbers,
            pbc_flag,
            cell,
        })
    }

    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.positions.nrows()
    }
}

/// 1:1 with `jqmc.jastrow_factor.Jastrow_one_body_data`.
pub struct JastrowOneBodyData {
    pub jastrow_1b_param: f64,
    pub jastrow_1b_type: String,
    pub structure_data: StructureData,
    pub core_electrons: Vec<f64>,
}

impl JastrowOneBodyData {
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        // jastrow_1b_param is a 0-d numpy array; __float__ extraction is exact.
        let jastrow_1b_param: f64 = obj.getattr("jastrow_1b_param")?.extract()?;
        let jastrow_1b_type: String = obj.getattr("jastrow_1b_type")?.extract()?;
        if !matches!(jastrow_1b_type.as_str(), "exp" | "pade") {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown jastrow_1b_type: {jastrow_1b_type}"
            )));
        }
        let structure_data = StructureData::from_py(&obj.getattr("structure_data")?)?;
        let core_electrons: Vec<f64> = obj.getattr("core_electrons")?.extract()?;
        Ok(JastrowOneBodyData {
            jastrow_1b_param,
            jastrow_1b_type,
            structure_data,
            core_electrons,
        })
    }
}

/// Mirrors `jqmc.jastrow_factor.Jastrow_three_body_data`: the
/// shared orbital basis + the `(orb_num, orb_num+1)` J3/J1 matrix. Owned so it
/// can live as a `JastrowData` field, so the value/force/stress kernels take it
/// with the rest of the Jastrow data.
pub struct J3Data {
    /// Orbital basis (AOs/MOs) shared across spins, `orb_data`.
    pub orb: crate::determinant::OrbData,
    /// J3/J1 matrix, shape `(orb_num, orb_num+1)`.
    pub j_matrix: Array2<f64>,
}

impl J3Data {
    /// Borrow the `(orb, j_matrix view)` pair the value/kinetic kernels consume.
    #[inline]
    pub fn as_ref(
        &self,
    ) -> (
        &crate::determinant::OrbData,
        numpy::ndarray::ArrayView2<'_, f64>,
    ) {
        (&self.orb, self.j_matrix.view())
    }
}

/// Combined `Jastrow_data` ({one,two,three}_body + DTN), mirroring
/// `jqmc.jastrow_factor.Jastrow_data`.
pub struct JastrowData {
    pub one_body: Option<JastrowOneBodyData>,
    pub two_body: Option<JastrowTwoBodyData>,
    pub three_body: Option<J3Data>,
    pub dtn: Option<crate::dtn::JastrowDtnData>,
}

impl JastrowData {
    /// Parse every Jastrow component. The J3 orbital must be a GTO/pGTO AO leaf
    /// ([`j3_orb_data`]); an inactive (all-zero `j_matrix`) J3 is skipped.
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_py_impl(obj, true)
    }

    /// J1 / J2 / DTN only; `three_body` is left `None`.
    ///
    /// The complex-twist parameter-derivative kernels ingest the J3 leaf SEPARATELY as a
    /// [`crate::complex_det::ComplexOrb`] (`parse_j3_complex`) and thread it explicitly --
    /// they never read `JastrowData::three_body`, so building a REAL
    /// [`crate::determinant::OrbData`] for it there would be dead work. Callers that DO
    /// consume `three_body` (the value / kinetic / native-sweep paths) use [`Self::from_py`].
    pub fn from_py_without_three_body(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_py_impl(obj, false)
    }

    fn from_py_impl(obj: &Bound<'_, PyAny>, want_three_body: bool) -> PyResult<Self> {
        let ob = obj.getattr("jastrow_one_body_data")?;
        let one_body = if ob.is_none() {
            None
        } else {
            Some(JastrowOneBodyData::from_py(&ob)?)
        };
        let tb = obj.getattr("jastrow_two_body_data")?;
        let two_body = if tb.is_none() {
            None
        } else {
            Some(JastrowTwoBodyData::from_py(&tb)?)
        };
        // three-body: skip an INACTIVE (all-zero coupling) J3 entirely, exactly
        // as the native sweep / Turbo do -- an all-zero j_matrix contributes
        // nothing, so `three_body = None` keeps the J3 streaming/eval off on
        // every value/kinetic path.
        let three_body = if !want_three_body {
            None
        } else {
            let j3d = obj.getattr("jastrow_three_body_data")?;
            if j3d.is_none() {
                None
            } else {
                // `j_matrix` may be a jnp ArrayImpl (j123 complex/PBC fixtures) --
                // coerce via np.asarray before the PyReadonlyArray extract.
                let np = obj.py().import("numpy")?;
                let jm: PyReadonlyArray2<f64> = np
                    .call_method1("asarray", (j3d.getattr("j_matrix")?,))?
                    .call_method1("astype", (np.getattr("float64")?,))?
                    .extract()?;
                let j_matrix = jm.as_array().as_standard_layout().into_owned();
                if j_matrix.iter().all(|&x| x == 0.0) {
                    None
                } else {
                    let orb = crate::determinant::OrbData::from_py(&j3_orb_data(&j3d)?)?;
                    Some(J3Data { orb, j_matrix })
                }
            }
        };
        let dtn = if obj.hasattr("jastrow_dtn_data")? {
            let dd = obj.getattr("jastrow_dtn_data")?;
            if dd.is_none() {
                None
            } else {
                Some(crate::dtn::JastrowDtnData::from_py(&dd)?)
            }
        } else {
            None
        };
        Ok(JastrowData {
            one_body,
            two_body,
            three_body,
            dtn,
        })
    }
}

/// The J3 orbital basis (`orb_data`) of a `Jastrow_three_body_data`, checked to be a
/// GTO/pGTO AO leaf: a molecular Cartesian/spherical GTO basis or its periodic pGTO
/// form (real, or phase-free complex storage). Every native J3 consumer reads the J3
/// orbital through this accessor, so an MO, composite, plane-wave or B-spline J3
/// basis is refused at the parse boundary instead of reaching a J3 kernel.
pub(crate) fn j3_orb_data<'py>(j3d: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let orb = j3d.getattr("orb_data")?;
    require_j3_gto_basis(&orb)?;
    Ok(orb)
}

/// Refuse a J3 orbital basis that is not a GTO/pGTO AO leaf (see [`j3_orb_data`]).
pub(crate) fn require_j3_gto_basis(orb: &Bound<'_, PyAny>) -> PyResult<()> {
    let gto_base = orb
        .py()
        .import("jqmc.atomic_orbital")?
        .getattr("AOs_GTO_base_data")?;
    if orb.is_instance(&gto_base)? {
        return Ok(());
    }
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "J3 requires a GTO/pGTO AO basis (Cartesian or spherical GTO, or its periodic pGTO \
         form); got {}. MO, composite, plane-wave and B-spline J3 bases are not supported.",
        orb.get_type().name()?
    )))
}

/// 1:1 with `jqmc.jastrow_factor.Jastrow_two_body_data`.
pub struct JastrowTwoBodyData {
    pub jastrow_2b_param: f64,
    pub jastrow_2b_type: String,
    pub pbc_flag: bool,
    /// Lattice matrix `(3, 3)` (rows are lattice vectors), only when periodic.
    pub cell: Option<Array2<f64>>,
}

impl JastrowTwoBodyData {
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let jastrow_2b_param: f64 = obj.getattr("jastrow_2b_param")?.extract()?;
        let jastrow_2b_type: String = obj.getattr("jastrow_2b_type")?.extract()?;
        if !matches!(jastrow_2b_type.as_str(), "exp" | "pade") {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown jastrow_2b_type: {jastrow_2b_type}"
            )));
        }
        let sd = obj.getattr("structure_data")?;
        let pbc_flag: bool = sd.getattr("pbc_flag")?.extract()?;
        let cell = if pbc_flag {
            Some(read_cell(&sd)?)
        } else {
            None
        };
        Ok(JastrowTwoBodyData {
            jastrow_2b_param,
            jastrow_2b_type,
            pbc_flag,
            cell,
        })
    }
}
