//! Constant-property, one-way fluid/solid energy configuration in SI.
use super::{FlowCase, Geometry, Span, NX, NY, NZ};
use serde::{Deserialize, Serialize};

/// Boussinesq body acceleration relative to a removed hydrostatic reference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuoyancyCase {
    pub expansion_per_k: f32,
    pub reference_temperature_k: f32,
    pub gravity_m_s2: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeltingCase {
    pub solidus_k: f32,
    pub liquidus_k: f32,
    pub latent_heat_j_kg: f32,
}
impl MeltingCase {
    pub(crate) fn initial_fraction(&self, temperature: f32) -> f32 {
        if temperature <= self.solidus_k {
            0.
        } else if temperature >= self.liquidus_k {
            1.
        } else {
            (temperature - self.solidus_k) / (self.liquidus_k - self.solidus_k)
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalAdvection {
    #[default]
    Upwind,
    MusclMinmod,
    MusclMc,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalCase {
    #[serde(default)]
    pub advection_scheme: ThermalAdvection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub melting: Option<MeltingCase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buoyancy: Option<BuoyancyCase>,
    pub initial_temperature_k: f32,
    pub inlet_temperature_k: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solid_initial_temperature_k: Option<f32>,
    pub fluid_cp_j_kg_k: f32,
    pub fluid_conductivity_w_m_k: f32,
    pub solid_density_kg_m3: f32,
    pub solid_cp_j_kg_k: f32,
    pub solid_conductivity_w_m_k: f32,
    pub solid_heat_source_w_m3: f32,
    #[serde(default)]
    pub lower_wall_temperature_k: Option<f32>,
    #[serde(default)]
    pub upper_wall_temperature_k: Option<f32>,
}

impl ThermalCase {
    pub(crate) fn validate(&self, case: &FlowCase) -> Result<(), String> {
        for (name, v) in [
            ("initial_temperature_k", self.initial_temperature_k),
            ("inlet_temperature_k", self.inlet_temperature_k),
            ("fluid_cp_j_kg_k", self.fluid_cp_j_kg_k),
            ("fluid_conductivity_w_m_k", self.fluid_conductivity_w_m_k),
            ("solid_density_kg_m3", self.solid_density_kg_m3),
            ("solid_cp_j_kg_k", self.solid_cp_j_kg_k),
            ("solid_conductivity_w_m_k", self.solid_conductivity_w_m_k),
        ] {
            if !(v.is_normal() && v > 0.) {
                return Err(format!(
                    "thermal.{name} must be finite, positive and representable on the GPU"
                ));
            }
        }
        if [
            self.solid_initial_temperature_k,
            self.lower_wall_temperature_k,
            self.upper_wall_temperature_k,
        ]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite() || v <= 0.)
        {
            return Err("prescribed temperatures must be positive and finite".into());
        }
        if let Some(m) = &self.melting {
            let equivalent = m.latent_heat_j_kg / self.solid_cp_j_kg_k;
            let f0 = m.initial_fraction(
                self.solid_initial_temperature_k
                    .unwrap_or(self.initial_temperature_k),
            );
            let hs = (m.solidus_k - self.initial_temperature_k) - equivalent * f0;
            let hl = hs + (m.liquidus_k - m.solidus_k) + equivalent;
            if matches!(case.geometry, Geometry::Empty)
                || !(m.solidus_k.is_finite()
                    && m.solidus_k > 0.
                    && m.liquidus_k.is_finite()
                    && m.liquidus_k >= m.solidus_k
                    && equivalent.is_normal()
                    && equivalent > 0.
                    && hs.is_finite()
                    && hl.is_finite()
                    && hl > hs
                    && (equivalent + (m.liquidus_k - m.solidus_k)).is_finite()
                    && (m.latent_heat_j_kg * self.solid_density_kg_m3).is_finite())
            {
                return Err("melting requires a fixed material region, positive latent heat and 0 < solidus_k <= liquidus_k at solver precision".into());
            }
        }
        if let Some(b) = &self.buoyancy {
            if !(b.expansion_per_k.is_normal()
                && b.expansion_per_k > 0.
                && b.reference_temperature_k.is_normal()
                && b.reference_temperature_k > 0.)
                || !b.gravity_m_s2.iter().all(|g| g.is_finite())
            {
                return Err("buoyancy requires finite gravity and positive thermal expansion and reference temperature".into());
            }
            if case.span == Span::Plane && b.gravity_m_s2[2] != 0. {
                return Err("nonzero spanwise buoyancy requires full span".into());
            }
            for temp in [
                Some(self.initial_temperature_k),
                Some(self.inlet_temperature_k),
                self.upper_wall_temperature_k,
                self.lower_wall_temperature_k,
            ]
            .into_iter()
            .flatten()
            {
                if b.expansion_per_k * (temp - b.reference_temperature_k) >= 1. {
                    return Err("Boussinesq linearized fluid density is nonpositive at a prescribed temperature".into());
                }
            }
        }
        if !self.solid_heat_source_w_m3.is_finite() {
            return Err("solid_heat_source_w_m3 must be finite".into());
        }
        if matches!(case.geometry, Geometry::Empty) && self.solid_heat_source_w_m3 != 0. {
            return Err("solid heat generation requires a solid region".into());
        }
        let capacity = [
            case.density_kg_m3 * self.fluid_cp_j_kg_k,
            self.solid_density_kg_m3 * self.solid_cp_j_kg_k,
        ];
        if capacity.iter().any(|v| !v.is_normal()) {
            return Err("volumetric heat capacity exceeds GPU numeric range".into());
        }
        let nz = if case.span == Span::Full {
            NZ as usize
        } else {
            1
        };
        let mask = if nz > 1 {
            case.volume_mask()
        } else {
            case.solid_mask()
        };
        let k = [
            f64::from(self.fluid_conductivity_w_m_k),
            f64::from(self.solid_conductivity_w_m_k),
        ];
        let k_face = 2. * k[0] * k[1] / (k[0] + k[1]);
        let nx = NX as usize;
        let plane = nx * NY as usize;
        let dt_over_h2 = f64::from(case.time_step_s) / f64::from(case.cell_size_m).powi(2);
        for (i, &material) in mask.iter().enumerate() {
            let (x, y) = (i % nx, (i % plane) / nx);
            let conduct = k[material as usize];
            let face = |j: usize| if mask[j] == material { conduct } else { k_face };
            let left = if x > 0 { face(i - 1) } else { 2. * conduct };
            let right = if x + 1 < nx { face(i + 1) } else { 0. };
            let lower = if y > 0 {
                face(i - nx)
            } else if self.lower_wall_temperature_k.is_some() {
                2. * conduct
            } else {
                0.
            };
            let upper = if y + 1 < NY as usize {
                face(i + nx)
            } else if self.upper_wall_temperature_k.is_some() {
                2. * conduct
            } else {
                0.
            };
            let span = if nz > 1 {
                face((i + plane) % mask.len()) + face((i + mask.len() - plane) % mask.len())
            } else {
                0.
            };
            let diffusion = (left + right + lower + upper + span) * dt_over_h2
                / f64::from(capacity[material as usize]);
            if diffusion > 1. {
                return Err(format!("explicit thermal diffusion limit exceeded in cell {i} (coefficient {diffusion:.4}); reduce time_step_s"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn heated() -> FlowCase {
        FlowCase {
            thermal: Some(ThermalCase {
                advection_scheme: Default::default(),
                melting: None,
                buoyancy: None,
                initial_temperature_k: 300.,
                inlet_temperature_k: 301.,
                solid_initial_temperature_k: None,
                fluid_cp_j_kg_k: 1000.,
                fluid_conductivity_w_m_k: 0.1,
                solid_density_kg_m3: 1000.,
                solid_cp_j_kg_k: 500.,
                solid_conductivity_w_m_k: 20.,
                solid_heat_source_w_m3: 1e6,
                lower_wall_temperature_k: None,
                upper_wall_temperature_k: Some(310.),
            }),
            ..FlowCase::default()
        }
    }
    #[test]
    fn thermal_case_roundtrip_and_stability_screen() {
        let mut case = heated();
        let text = serde_json::to_string(&case).unwrap();
        assert_eq!(FlowCase::parse(&text).unwrap(), case);
        case.thermal.as_mut().unwrap().fluid_conductivity_w_m_k = 5000.;
        assert!(case.validate().unwrap_err().contains("thermal diffusion"));
        let mut case = heated();
        case.geometry = Geometry::Empty;
        assert!(case
            .validate()
            .unwrap_err()
            .contains("solid heat generation"));
    }
}
