//! Versioned instantaneous fields for engineering post-processing and model training.
use crate::{mac_faces::FaceGrid, ReplayPlan, Solver, Span, NX, NY, NZ};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::json;
use std::fmt::Write;
use wgpu::{util::DeviceExt, BufferUsages as U};

/// Replays consume only the embedded simulation inputs. A field-data reader
/// independently validates arrays when using the stored numerical result.
pub(crate) fn embedded_run(vti: &str) -> Result<String, String> {
    use xml::reader::{EventReader, XmlEvent};
    let mut path = Vec::new();
    let mut encoded = String::new();
    let mut manifest = false;
    for event in EventReader::from_str(vti) {
        match event.map_err(|e| format!("invalid VTI: {e}"))? {
            XmlEvent::StartElement {
                name, attributes, ..
            } => {
                path.push(name.local_name);
                let attr = |key: &str| {
                    attributes
                        .iter()
                        .find(|a| a.name.local_name == key)
                        .map(|a| a.value.as_str())
                };
                if path.len() == 1
                    && (path[0] != "VTKFile"
                        || !matches!(attr("type"), Some("ImageData") | Some("RectilinearGrid"))
                        || attr("byte_order") != Some("LittleEndian")
                        || attr("compressor").is_some()
                        || attr("header_type").unwrap_or("UInt32") != "UInt32")
                {
                    return Err("expected uncompressed little-endian CFD VTI".into());
                }
                if (path == ["VTKFile", "ImageData", "FieldData", "DataArray"]
                    || path == ["VTKFile", "RectilinearGrid", "FieldData", "DataArray"])
                    && attr("Name") == Some("manifest_utf8")
                {
                    if attr("type") != Some("UInt8") || attr("format") != Some("binary") {
                        return Err("unsupported CFD manifest encoding".into());
                    }
                    manifest = true;
                }
            }
            XmlEvent::Characters(text) | XmlEvent::CData(text) if manifest => {
                encoded.push_str(&text)
            }
            XmlEvent::EndElement { .. } => {
                if manifest {
                    encoded.retain(|c| !c.is_ascii_whitespace());
                    let bytes = STANDARD
                        .decode(encoded)
                        .map_err(|e| format!("invalid VTI manifest base64: {e}"))?;
                    let (header, body) =
                        bytes.split_at_checked(4).ok_or("truncated VTI manifest")?;
                    if u32::from_le_bytes(header.try_into().unwrap()) as usize != body.len() {
                        return Err("VTI manifest byte count mismatch".into());
                    }
                    #[derive(serde::Deserialize)]
                    struct Manifest {
                        format: String,
                        solver_revision: String,
                        step: u32,
                        run: serde_json::Value,
                    }
                    let mut m: Manifest = serde_json::from_slice(body)
                        .map_err(|e| format!("invalid field manifest: {e}"))?;
                    if m.format != "lightweight-cfd-field-v1"
                        || m.run.get("steps").and_then(|v| v.as_u64()) != Some(u64::from(m.step))
                    {
                        return Err("unsupported field format or inconsistent snapshot step".into());
                    }
                    m.run["solver_revision"] = m.solver_revision.into();
                    return Ok(m.run.to_string());
                }
                path.pop();
            }
            _ => {}
        }
    }
    Err("missing CFD field manifest".into())
}

fn data_array(
    xml: &mut String,
    name: &str,
    kind: &str,
    components: usize,
    tuples: usize,
    bytes: &[u8],
) {
    writeln!(xml, "<DataArray type=\"{kind}\" Name=\"{name}\" NumberOfComponents=\"{components}\" NumberOfTuples=\"{tuples}\" format=\"binary\">").unwrap();
    let mut block = Vec::with_capacity(4 + bytes.len());
    block.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    block.extend_from_slice(bytes);
    STANDARD.encode_string(block, xml);
    xml.push_str("</DataArray>\n");
}

fn floats(xml: &mut String, name: &str, components: usize, values: &[f32]) {
    #[cfg(target_endian = "big")]
    let swapped: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    #[cfg(target_endian = "big")]
    let bytes = swapped.as_slice();
    #[cfg(target_endian = "little")]
    let bytes = bytemuck::cast_slice(values);
    data_array(
        xml,
        name,
        "Float32",
        components,
        values.len() / components,
        bytes,
    );
}

impl Solver {
    // Copy all accepted physical fields in one submission and map once. The
    // thermal display shader handles both sensible and latent heat states.
    async fn field_readback(&self, depth: usize) -> Result<Vec<f32>, String> {
        let thermal_layer = self.thermal.as_ref().map_or(0, |t| t.slice.size());
        let heat_offset = self.velocity.size() + self.pressure.size();
        let size = heat_offset + thermal_layer * depth as u64;
        let buffer = |size, usage, label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let staging = buffer(size, U::COPY_DST | U::MAP_READ, "accepted field export");
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.velocity, 0, &staging, 0, self.velocity.size());
        encoder.copy_buffer_to_buffer(
            &self.pressure,
            0,
            &staging,
            self.velocity.size(),
            self.pressure.size(),
        );
        if let Some(thermal) = &self.thermal {
            // Restore the exact displayed slice and parameters before any later
            // command can observe our layer selection, including after rollback.
            let saved = buffer(
                16 + thermal_layer,
                U::COPY_SRC | U::COPY_DST,
                "preserve display during export",
            );
            encoder.copy_buffer_to_buffer(&self.params, 0, &saved, 0, 16);
            encoder.copy_buffer_to_buffer(&thermal.slice, 0, &saved, 16, thermal_layer);
            let params: Vec<_> = (0..depth)
                .map(|layer| {
                    [
                        self.display_inlet.to_bits(),
                        layer as u32,
                        self.obstacle as u32,
                        0,
                    ]
                })
                .collect();
            let layers = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("export layers"),
                    contents: bytemuck::cast_slice(&params),
                    usage: U::COPY_SRC,
                });
            for layer in 0..depth as u64 {
                encoder.copy_buffer_to_buffer(&layers, 16 * layer, &self.params, 0, 16);
                thermal.display(&mut encoder);
                encoder.copy_buffer_to_buffer(
                    &thermal.slice,
                    0,
                    &staging,
                    heat_offset + layer * thermal_layer,
                    thermal_layer,
                );
            }
            encoder.copy_buffer_to_buffer(&saved, 0, &self.params, 0, 16);
            encoder.copy_buffer_to_buffer(&saved, 16, &thermal.slice, 0, thermal_layer);
        }
        self.queue.submit([encoder.finish()]);
        self.download_floats(&staging, size).await
    }

    /// @entry Export the current accepted state and the matching replay to VTK ImageData.
    pub async fn field_vti(&self, plan: ReplayPlan) -> Result<String, String> {
        let plan = self.checked_snapshot_plan(plan)?;
        let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
        let depth = if self.case.span == Span::Plane { 1 } else { nz };
        let active = nx * ny * depth;
        let raw = self.field_readback(depth).await?;
        if raw.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite value in accepted field".into());
        }
        let (vel, tail) = raw.split_at(4 * active);
        let (kinematic, thermal) = tail.split_at(active);
        let full_q: Vec<f32> = kinematic
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                q + self.case.kinematic_drive_drop() * (1. - ((i % nx) as f32 + 0.5) / nx as f32)
            })
            .collect();
        let faces = FaceGrid::from_gpu(vel, &self.case, self.display_inlet, depth);
        let dx = self.case.cell_size_m;
        let time = f64::from(self.step) * f64::from(self.case.time_step_s);
        let mask: Vec<_> = self
            .cut_mesh
            .as_ref()
            .map_or_else(|| self.case.volume_mask(), |mesh| mesh.mask.clone())
            .into_iter()
            .map(|m| m as u8)
            .collect();
        let cells = mask.len();
        let mut centered = Vec::with_capacity(3 * cells);
        let mut pressure = Vec::with_capacity(cells);
        let mut divergence = Vec::with_capacity(cells);
        let mut peak = 0f32;
        for (c, &solid) in mask.iter().enumerate() {
            let (uvw, div) = faces.cell_values(c, &self.case, self.cut_mesh.as_ref());
            centered.extend_from_slice(&uvw);
            pressure
                .push(full_q[c % active] * self.case.density_kg_m3 + self.case.outlet_pressure_pa);
            divergence.push(div);
            if solid == 0 {
                peak = peak.max(div.abs());
            }
        }
        let manifest = json!({
            "body_wall_method":if self.cut_mesh.is_some() {"cut_cells"} else if self.case.immersed_wall.is_some() {"immersed_direct_forcing"} else {"voxel_faces"},
            "cut_geometry_diagnostics":self.cut_mesh.as_ref().map(|mesh| &mesh.diagnostics),
            "format":"lightweight-cfd-field-v1", "solver_revision":crate::solver_revision(),
            "device":self.device_description(),"run":plan,"accepted_batches_fnv1a64":format!("{:016x}",self.accepted_batches_hash),
            "initial_flow_audit":self.initial_flow_audit(),"sampling":"instantaneous","step":self.step,"time_s":time,"grid_cells":[nx,ny,nz],
            "cell_edges_m":self.case.cell_edges_m,"active_depth":depth,"origin_m":[0,0,0],"spacing_m":[dx,dx,dx],"order":"x-fastest, then y, then z",
            "positive_axes":["downstream","channel height",if self.case.wind_tunnel.is_some() {"test-section span"} else {"periodic span"}],"cell_center_offset_cells":[0.5,0.5,0.5],
            "mac_faces":{"u_xface_m_s":{"shape_zyx":[nz,ny,nx+1],"offset_xyz_cells":[0,0.5,0.5]},
                         "v_yface_m_s":{"shape_zyx":[nz,ny+1,nx],"offset_xyz_cells":[0.5,0,0.5]},
                         "w_zface_m_s":{"shape_zyx":[nz+1,ny,nx],"offset_xyz_cells":[0.5,0.5,0]}},
            "velocity_mapping":"arithmetic mean of the two bounding component faces",
            "flow_valid_where":"solid_mask == 0","phase_valid_where":"solid_mask == 1 when liquid_fraction is present",
            "pressure_datum_pa":self.case.outlet_pressure_pa,"inlet_speed_basis":if self.case.inlet==crate::Inlet::Pressure {"solved_area_mean"}else if self.case.axial_inlet_profile.is_some() {"prescribed_aperture_area_mean"}else{"prescribed_profile_amplitude"},"accepted_inlet_m_s":self.display_inlet,
            "max_abs_fluid_divergence_s_inv":peak,"divergence_tolerance_s_inv":self.divergence_tolerance_per_s()
        });
        let extent = format!("0 {nx} 0 {ny} 0 {nz}");
        let mut xml=format!("<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">\n<ImageData WholeExtent=\"{extent}\" Origin=\"0 0 0\" Spacing=\"{dx} {dx} {dx}\">\n<FieldData>\n<DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">{time}</DataArray>\n");
        if self.case.cell_edges_m.is_some() {
            xml=format!("<?xml version=\"1.0\"?>\n<VTKFile type=\"RectilinearGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">\n<RectilinearGrid WholeExtent=\"{extent}\"><FieldData>\n<DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">{time}</DataArray>\n");
        }
        let metadata = manifest.to_string();
        data_array(
            &mut xml,
            "manifest_utf8",
            "UInt8",
            1,
            metadata.len(),
            metadata.as_bytes(),
        );
        floats(&mut xml, "u_xface_m_s", 1, &faces.x);
        floats(&mut xml, "v_yface_m_s", 1, &faces.y);
        floats(&mut xml, "w_zface_m_s", 1, &faces.z);
        if let Some(mesh) = &self.cut_mesh {
            let inlet: Vec<_> = mesh.packed[cells..].iter().map(|row| row[0]).collect();
            floats(&mut xml, "inlet_open_fraction", 1, &inlet);
        }
        writeln!(xml,"</FieldData>\n<Piece Extent=\"{extent}\"><CellData Scalars=\"pressure_pa\" Vectors=\"velocity_m_s\">").unwrap();
        floats(&mut xml, "pressure_pa", 1, &pressure);
        floats(
            &mut xml,
            "kinematic_pressure_m2_s2",
            1,
            &full_q.repeat(nz / depth),
        );
        floats(&mut xml, "velocity_m_s", 3, &centered);
        floats(&mut xml, "divergence_s_inv", 1, &divergence);
        data_array(&mut xml, "solid_mask", "UInt8", 1, cells, &mask);
        if let Some(mesh) = &self.cut_mesh {
            let fractions: Vec<_> = mesh.packed[..cells]
                .iter()
                .flat_map(|row| row[..3].iter().copied())
                .collect();
            let volume: Vec<_> = mesh.packed[..cells].iter().map(|row| row[3]).collect();
            floats(&mut xml, "positive_face_open_fraction", 3, &fractions);
            floats(&mut xml, "fluid_volume_fraction", 1, &volume);
        }
        if !thermal.is_empty() {
            let layer_width = thermal.len() / depth;
            for (a, name) in ["temperature_k", "liquid_fraction"]
                .iter()
                .take(layer_width / (nx * ny))
                .enumerate()
            {
                let mut field = Vec::with_capacity(cells);
                for k in 0..nz {
                    let offset = (k % depth) * layer_width + a * nx * ny;
                    field.extend_from_slice(&thermal[offset..offset + nx * ny]);
                }
                floats(&mut xml, name, 1, &field);
            }
        }
        if let Some(edges) = &self.case.cell_edges_m {
            xml.push_str("</CellData><Coordinates>\n");
            for (name, e) in ["X", "Y", "Z"].iter().zip(edges) {
                floats(&mut xml, name, 1, e);
            }
            xml.push_str("</Coordinates></Piece></RectilinearGrid></VTKFile>\n");
        } else {
            xml.push_str("</CellData></Piece></ImageData></VTKFile>\n");
        }
        Ok(xml)
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
impl Solver {
    /// @entry Packed instantaneous cell-centre velocity and pressure for the 3D viewer.
    /// The trailing value is the maximum absolute fluid-cell divergence in 1/s.
    pub async fn volume_frame(&self) -> Result<Vec<f32>, String> {
        if self.case.span != Span::Full || self.thermal.is_some() {
            return Err("volume preview requires a full-span isothermal flow".into());
        }
        let mask = self
            .cut_mesh
            .as_ref()
            .map_or_else(|| self.case.volume_mask(), |mesh| mesh.mask.clone());
        let raw = self.field_readback(NZ as usize).await?;
        if raw.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite value in accepted field".into());
        }
        let (vel, q) = raw.split_at(4 * mask.len());
        let faces = FaceGrid::from_gpu(vel, &self.case, self.display_inlet, NZ as usize);
        let mut frame = Vec::with_capacity(4 * mask.len() + 1);
        let mut peak = 0f32;
        for (c, &solid) in mask.iter().enumerate() {
            let (velocity, divergence) = faces.cell_values(c, &self.case, self.cut_mesh.as_ref());
            frame.extend_from_slice(&velocity);
            let lift = self.case.kinematic_drive_drop()
                * (1. - ((c % NX as usize) as f32 + 0.5) / NX as f32);
            frame.push((q[c] + lift) * self.case.density_kg_m3 + self.case.outlet_pressure_pa);
            if solid == 0 {
                peak = peak.max(divergence.abs());
            }
        }
        frame.push(peak);
        Ok(frame)
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Solver {
    pub async fn export_field_vti(&self, run: &str) -> Result<String, String> {
        self.field_vti(ReplayPlan::parse(run)?).await
    }
}
