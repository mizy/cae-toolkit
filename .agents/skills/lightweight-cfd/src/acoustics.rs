//! Compact, stationary loading dipole in an unbounded homogeneous medium.
//! The stored streamwise drag is the fluid force on the body. Its negative is
//! the source force on the fluid. Only an axial receiver needs this component.
use crate::{Pressure, ReplayCursor, ReplayPlan, Solver, NX, NY, NZ};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Observer {
    pub axial_offset_m: f64,
    pub sound_speed_m_s: f64,
    pub reference_pressure_pa: f64,
    pub first_step: u32,
    pub samples: usize,
    #[serde(default)]
    pub band_hz: Option<[f64; 2]>,
}

impl Observer {
    fn validate(&self, plan: &ReplayPlan) -> Result<u32, String> {
        if !plan.case().is_volumetric() {
            return Err(
                "axial loading noise requires a finite 3D body and a whole-body force".into(),
            );
        }
        if !self.axial_offset_m.is_finite()
            || self.axial_offset_m == 0.
            || !self.sound_speed_m_s.is_finite()
            || self.sound_speed_m_s <= 0.
            || !self.reference_pressure_pa.is_finite()
            || self.reference_pressure_pa <= 0.
        {
            return Err(
                "use a finite nonzero axial offset, positive sound speed and reference pressure"
                    .into(),
            );
        }
        if !(8..=65536).contains(&self.samples) || !self.samples.is_power_of_two() {
            return Err("samples must be a power of two between 8 and 65536".into());
        }
        if let Some([low, high]) = self.band_hz {
            let fs = 1. / f64::from(plan.case().time_step_s);
            let df = fs / self.samples as f64;
            if !(low.is_finite()
                && high.is_finite()
                && low > 0.
                && low < high
                && high <= fs / 2.
                && (low / df).ceil() <= (high / df).floor())
            {
                return Err("band_hz must span a positive FFT bin within Nyquist".into());
            }
        }
        // Two halo samples on each side for the centred derivative.
        let end = self
            .first_step
            .checked_add(self.samples as u32 + 1)
            .ok_or("sample interval overflows")?;
        if self.first_step < 3 || end > plan.steps() {
            return Err(format!(
                "force record needs steps first_step-2 through {end}; available 1..{}",
                plan.steps()
            ));
        }
        Ok(end)
    }
}

#[derive(Serialize)]
struct Spectrum {
    bin_width_hz: f64,
    hann_psd_pa2_per_hz: Vec<f64>,
    peak_bin_hz: Option<f64>,
}

// Radix-2 DFT of a real, zero-mean record with a periodic Hann taper.
// The one-sided density integrates to the window-weighted mean square.
fn spectrum(p: &[f64], mean: f64, dt: f64) -> Spectrum {
    let n = p.len();
    let mut real = vec![0.; n];
    let mut imag = vec![0.; n];
    let mut w2 = 0.;
    for (i, &value) in p.iter().enumerate() {
        let window = 0.5 * (1. - (2. * PI * i as f64 / n as f64).cos());
        let j = i.reverse_bits() >> (usize::BITS - n.trailing_zeros());
        real[j] = (value - mean) * window;
        w2 += window * window;
    }
    let mut size = 2;
    while size <= n {
        let (sin, cos) = (-2. * PI / size as f64).sin_cos();
        for start in (0..n).step_by(size) {
            let (mut wr, mut wi) = (1., 0.);
            for i in start..start + size / 2 {
                let j = i + size / 2;
                let tr = wr * real[j] - wi * imag[j];
                let ti = wi * real[j] + wr * imag[j];
                real[j] = real[i] - tr;
                imag[j] = imag[i] - ti;
                real[i] += tr;
                imag[i] += ti;
                (wr, wi) = (wr * cos - wi * sin, wi * cos + wr * sin);
            }
        }
        size *= 2;
    }
    let psd: Vec<_> = (0..=n / 2)
        .map(|k| {
            let sides = if k == 0 || k == n / 2 { 1. } else { 2. };
            sides * dt / w2 * (real[k] * real[k] + imag[k] * imag[k])
        })
        .collect();
    let df = 1. / (n as f64 * dt);
    let peak = (1..psd.len())
        .max_by(|&a, &b| psd[a].total_cmp(&psd[b]))
        .filter(|&k| psd[k] > 0.);
    Spectrum {
        bin_width_hz: df,
        hann_psd_pa2_per_hz: psd,
        peak_bin_hz: peak.map(|k| k as f64 * df),
    }
}

/// @entry Average overlapping pressure spectra using the axial receiver's Hann PSD in Pa²/Hz.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn pressure_welch_psd(
    pressure: &[f64],
    sample_rate_hz: f64,
    segment: usize,
) -> Result<Vec<f64>, String> {
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.
        || !(8..=65536).contains(&segment)
        || !segment.is_power_of_two()
        || pressure.len() < segment
        || !pressure.iter().all(|p| p.is_finite())
    {
        return Err("Welch requires finite pressure, a positive sample rate and a full power-of-two segment".into());
    }
    let mut psd = vec![0.; segment / 2 + 1];
    let mut count = 0;
    for block in pressure.windows(segment).step_by(segment / 2) {
        let mean = block.iter().sum::<f64>() / segment as f64;
        let part = spectrum(block, mean, 1. / sample_rate_hz);
        for (avg, value) in psd.iter_mut().zip(part.hann_psd_pa2_per_hz) {
            *avg += value;
        }
        count += 1;
    }
    for value in &mut psd {
        *value /= f64::from(count);
    }
    Ok(psd)
}

#[derive(Serialize)]
struct Radiation {
    receiver_first_time_s: f64,
    travel_time_s: f64,
    sample_interval_s: f64,
    pressure_pa: Vec<f64>,
    ac_rms_pa: f64,
    ac_spl_db: Option<f64>,
    spectrum: Spectrum,
}

fn radiation(f: &[f64], dt: f64, observer: &Observer) -> Result<Radiation, String> {
    let r = observer.axial_offset_m.abs();
    let delay = r / observer.sound_speed_m_s;
    let gain = -observer.axial_offset_m.signum() / (4. * PI * r * observer.sound_speed_m_s);
    let p: Vec<_> = f
        .windows(5)
        .map(|w| gain * (8. * (w[3] - w[1]) - (w[4] - w[0])) / (12. * dt))
        .collect();
    let mean = p.iter().sum::<f64>() / p.len() as f64;
    let rms = (p.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / p.len() as f64).sqrt();
    let spl = (rms > 0.).then(|| 20. * (rms.log10() - observer.reference_pressure_pa.log10()));
    let spectrum = spectrum(&p, mean, dt);
    let first = f64::from(observer.first_step) * dt + delay;
    if !rms.is_finite()
        || !first.is_finite()
        || !spectrum.hann_psd_pa2_per_hz.iter().all(|v| v.is_finite())
    {
        return Err("receiver parameters exceed numerical range".into());
    }
    Ok(Radiation {
        receiver_first_time_s: first,
        travel_time_s: delay,
        sample_interval_s: dt,
        pressure_pa: p,
        ac_rms_pa: rms,
        ac_spl_db: spl,
        spectrum,
    })
}

const FORMAT: &str = "lightweight-cfd-axial-dipole-v1";
#[derive(Deserialize, Serialize)]
struct ProjectionCheck {
    checked_through_step: u32,
    tolerance_per_s: f32,
    peak_divergence_per_s: f32,
}

#[derive(Deserialize, Serialize)]
struct Loading {
    source_run: serde_json::Value,
    force_solver_revision: String,
    device: String,
    force_first_step: u32,
    #[serde(default)]
    source_projection: Option<ProjectionCheck>,
    streamwise_drag_n: Vec<f64>,
}

fn source_geometry(plan: &ReplayPlan, observer: &Observer) -> Result<([f64; 3], f64), String> {
    let case = plan.case();
    let h = f64::from(case.cell_size_m);
    let mut lo = [u32::MAX; 3];
    let mut hi = [0; 3];
    for (i, _) in case
        .volume_mask()
        .into_iter()
        .enumerate()
        .filter(|(_, c)| *c != 0)
    {
        let i = i as u32;
        for (axis, x) in [i % NX, (i / NX) % NY, i / (NX * NY)]
            .into_iter()
            .enumerate()
        {
            lo[axis] = lo[axis].min(x);
            hi[axis] = hi[axis].max(x + 1);
        }
    }
    let centre = std::array::from_fn(|a| 0.5 * h * f64::from(hi[a] + lo[a]));
    let size = h
        * (0..3)
            .map(|a| f64::from(hi[a] - lo[a]).powi(2))
            .sum::<f64>()
            .sqrt();
    if observer.axial_offset_m.abs() <= size * 0.5 {
        return Err("place receiver outside the source bounding sphere".into());
    }
    Ok((centre, size))
}

async fn recompute(plan: ReplayPlan, observer: &Observer, last: u32) -> Result<Loading, String> {
    let case = plan.case();
    let span = f64::from(NZ) * f64::from(case.cell_size_m);
    let mut solver = Solver::from_case(case).await?;
    let mut cursor = ReplayCursor::new(plan);
    let mut force = Vec::with_capacity(observer.samples + 4);
    let mut step = 0;
    let mut peak_divergence = 0f32;
    while step < last {
        let count = cursor.next_count();
        if count == 0 {
            return Err("source history ended before selected window".into());
        }
        let mode = cursor.pressure();
        solver.select_rbf(mode == Pressure::Rbf)?;
        let frames = solver
            .advance_batch(cursor.speed(), 4, mode != Pressure::Baseline, count)
            .await?;
        for m in frames.chunks_exact(7) {
            step += 1;
            peak_divergence = peak_divergence.max(m[4]);
            if (observer.first_step - 2..=last).contains(&step) {
                force.push(f64::from(m[0]) * span);
            }
        }
    }
    Ok(Loading {
        source_run: serde_json::to_value(cursor.plan()).map_err(|e| e.to_string())?,
        force_solver_revision: crate::solver_revision(),
        device: solver.device_description(),
        force_first_step: observer.first_step - 2,
        source_projection: Some(ProjectionCheck {
            checked_through_step: step,
            tolerance_per_s: solver.divergence_tolerance_per_s(),
            peak_divergence_per_s: peak_divergence,
        }),
        streamwise_drag_n: force,
    })
}

/// @entry A run is recomputed; an explicitly selected acoustic record reuses
/// its measured force window. Receiver evaluation never changes the source CFD.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub async fn axial_sound_json(input: &str, settings: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    struct Header {
        format: String,
    }
    let header: Header = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let observer: Observer = serde_json::from_str(settings).map_err(|e| e.to_string())?;
    let cached = header.format == FORMAT;
    let stored = if cached {
        Some(serde_json::from_str::<Loading>(input).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let plan = if let Some(source) = &stored {
        ReplayPlan::parse(&source.source_run.to_string())?
    } else {
        ReplayPlan::parse(input)?
    };
    if plan.case().cell_edges_m.is_some() {
        return Err("acoustic loading reports currently require a uniform lattice".into());
    }
    let last = observer.validate(&plan)?;
    if let Some(check) = stored
        .as_ref()
        .and_then(|source| source.source_projection.as_ref())
    {
        if check.checked_through_step < last
            || check.checked_through_step > plan.steps()
            || check.tolerance_per_s != plan.case().divergence_tolerance_per_s()
            || !(0. ..=check.tolerance_per_s).contains(&check.peak_divergence_per_s)
        {
            return Err(
                "stored projection check disagrees with the source run or requested window".into(),
            );
        }
    }
    let (centre, size) = source_geometry(&plan, &observer)?;
    let dt = f64::from(plan.case().time_step_s);
    let source = if let Some(source) = stored {
        source
    } else {
        recompute(plan, &observer, last).await?
    };
    let start = (observer.first_step - 2)
        .checked_sub(source.force_first_step)
        .ok_or("requested window starts before the stored force record")? as usize;
    let end = start
        .checked_add(observer.samples + 4)
        .ok_or("window offset overflow")?;
    let force = source
        .streamwise_drag_n
        .get(start..end)
        .ok_or("requested window extends beyond the stored force record")?;
    if !force.iter().all(|f| f.is_finite()) {
        return Err("non-finite force samples".into());
    }
    let signal = radiation(force, dt, &observer)?;
    let derivative_gain = signal.spectrum.peak_bin_hz.map(|f| {
        let x = 2. * PI * f * dt;
        (8. * x.sin() - (2. * x).sin()) / (6. * x)
    });
    let wave_number = signal
        .spectrum
        .peak_bin_hz
        .map(|f| 2. * PI * f / observer.sound_speed_m_s);
    let band=observer.band_hz.map(|limits|{
        let df=signal.spectrum.bin_width_hz;
        let first=(limits[0]/df).ceil() as usize;
        let last=((limits[1]/df).floor() as usize).min(observer.samples/2);
        let bins=&signal.spectrum.hann_psd_pa2_per_hz[first..=last];
        let rms=(df*bins.iter().sum::<f64>()).sqrt();
        let peak=bins.iter().enumerate().max_by(|(_,a),(_,b)|a.total_cmp(b))
            .filter(|(_,p)|**p>0.).map(|(i,_)|(i+first) as f64*df);
        serde_json::json!({"limits_hz":limits,"first_bin_hz":first as f64*df,"last_bin_hz":last as f64*df,
             "peak_bin_hz":peak,"hann_band_rms_pa":rms,"hann_band_spl_db":(rms>0.).then(||20.*(rms.log10()-observer.reference_pressure_pa.log10()))})
    });
    serde_json::to_string(&serde_json::json!({
        "format":FORMAT,"solver_revision":crate::solver_revision(),
        "source_run":source.source_run,"source_projection":source.source_projection,"device":source.device,"force_solver_revision":source.force_solver_revision,"observer":observer,
        "load_origin":if cached{"stored-force-window"}else{"solver-replay"},
        "source_model":"single fixed compact loading dipole, force on fluid = negative whole-body streamwise drag, free-field radiation",
        "force_first_step":observer.first_step-2,"streamwise_drag_n":force,
        "peak_derivative_amplitude_ratio":derivative_gain, "source_centre_m":centre,"raster_diagonal_m":size,"receiver_distance_over_diagonal":observer.axial_offset_m.abs()/size,
        "peak_k_times_diagonal":wave_number.map(|k|k*size),"peak_k_times_distance":wave_number.map(|k|k*observer.axial_offset_m.abs()),
        "band":band,"signal":signal
    })).map_err(|e|e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn observer() -> Observer {
        Observer {
            axial_offset_m: 100.,
            sound_speed_m_s: 340.,
            reference_pressure_pa: 2e-5,
            first_step: 33,
            samples: 1024,
            band_hz: None,
        }
    }
    #[test]
    fn harmonic_load_recovers_signed_pressure_arrival_peak_and_psd_integral() {
        let mut o = observer();
        let dt = 1. / 1024.;
        let frequency = 32.;
        let amp = 1.7;
        let omega = 2. * PI * frequency;
        let f: Vec<_> = (0..o.samples + 4)
            .map(|i| 5. + amp * (omega * (i + o.first_step as usize - 2) as f64 * dt).sin())
            .collect();
        let result = radiation(&f, dt, &o).unwrap();
        let expected_amp = amp * omega / (4. * PI * 340. * 100.);
        for (i, p) in result.pressure_pa.iter().enumerate() {
            let retarded = result.receiver_first_time_s + i as f64 * dt - result.travel_time_s;
            assert!((p + expected_amp * (omega * retarded).cos()).abs() < expected_amp * 6e-5);
        }
        assert_eq!(result.spectrum.peak_bin_hz, Some(frequency));
        assert!((result.travel_time_s - 100. / 340.).abs() < 1e-12);
        assert!((result.ac_rms_pa * 2f64.sqrt() / expected_amp - 1.).abs() < 6e-5);
        let power =
            result.spectrum.hann_psd_pa2_per_hz.iter().sum::<f64>() * result.spectrum.bin_width_hz;
        assert!((power / result.ac_rms_pa.powi(2) - 1.).abs() < 1e-10);
        o.axial_offset_m = -200.;
        let other = radiation(&f, dt, &o).unwrap();
        assert!((other.ac_spl_db.unwrap() - result.ac_spl_db.unwrap() + 6.020599913).abs() < 1e-8);
        assert!((other.pressure_pa[0] * 2. + result.pressure_pa[0]).abs() < 1e-12);
    }
    #[test]
    fn constant_drag_has_zero_radiation_and_no_fabricated_decibel_floor() {
        let o = observer();
        let result = radiation(&vec![0.123; o.samples + 4], 0.0025, &o).unwrap();
        assert_eq!(result.ac_rms_pa, 0.);
        assert_eq!(result.ac_spl_db, None);
        assert_eq!(result.spectrum.peak_bin_hz, None);
    }
    #[test]
    fn observer_rejects_plane_and_out_of_record_windows() {
        let mut c = crate::FlowCase::default();
        let mut o = observer();
        assert!(o
            .validate(&ReplayPlan::from_case(c.clone(), 1100).unwrap())
            .is_err());
        c.span = crate::Span::Full;
        c.geometry = crate::Geometry::VoxelBody {
            solid_runs: vec![[10000, 4]],
        };
        let plan = ReplayPlan::from_case(c, 1100).unwrap();
        assert_eq!(o.validate(&plan).unwrap(), 1058);
        o.samples = 1000;
        assert!(o.validate(&plan).is_err());
        o.samples = 1024;
        o.first_step = 100;
        assert!(o.validate(&plan).is_err());
        o.first_step = 2;
        assert!(o.validate(&plan).is_err());
    }
}
