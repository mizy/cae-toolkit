//! Replay consumes the case and its controls; recorded numerical fields are ignored.
use crate::{FlowCase, Pressure, MAX_BATCH};
use serde::{Deserialize, Serialize};

pub const REPLAY_FORMAT: &str = "lightweight-cfd-run-v1";

pub(crate) const EMPTY_BATCH_HASH: u64 = 0xcbf29ce484222325;
/// Bind field provenance to the actual accepted batches, including method changes.
pub(crate) fn batch_hash(previous: u64, count: u32, speed: f32, pressure: Pressure) -> u64 {
    let mode = match pressure {
        Pressure::Baseline => 0,
        Pressure::Learned => 1,
        Pressure::Rbf => 2,
    };
    count
        .to_le_bytes()
        .into_iter()
        .chain(speed.to_le_bytes())
        .chain([mode])
        .fold(previous, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ControlChange {
    step: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    inlet_speed_m_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pressure: Option<Pressure>,
}

#[derive(Deserialize, Serialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    count: u32,
    repeats: u32,
}

impl Batch {
    pub(crate) fn append(batches: &mut Vec<Self>, count: u32) {
        if let Some(last) = batches.last_mut().filter(|b| b.count == count) {
            last.repeats += 1;
        } else {
            batches.push(Self { count, repeats: 1 });
        }
    }
}

#[derive(Deserialize, Serialize)]
struct Schedule {
    format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    solver_revision: Option<String>,
    case: FlowCase,
    steps: u32,
    #[serde(default)]
    changes: Vec<ControlChange>,
    #[serde(default)]
    batches: Vec<Batch>,
}

impl Schedule {
    pub fn from_case(case: FlowCase, steps: u32) -> Result<Self, String> {
        Self {
            format: REPLAY_FORMAT.into(),
            solver_revision: None,
            case,
            steps,
            changes: vec![],
            batches: vec![],
        }
        .validate()
    }

    /// Serde skips unknown top-level fields, including large metrics and sections.
    pub fn parse(text: &str) -> Result<Self, String> {
        serde_json::from_str::<Self>(text)
            .map_err(|e| format!("invalid replay JSON: {e}"))?
            .validate()
    }

    fn validate(mut self) -> Result<Self, String> {
        if self.format != REPLAY_FORMAT {
            return Err(format!("unsupported run format {}", self.format));
        }
        self.case.validate()?;
        let mut config = self.case.clone();
        let mut checked_modes = vec![config.pressure];
        let mut previous = 0;
        for change in &self.changes {
            if change.step <= previous || change.step > self.steps {
                return Err("change steps must be strictly increasing and within 1..=steps".into());
            }
            if change.pressure.is_none() && change.inlet_speed_m_s.is_none() {
                return Err("each change requires inlet_speed_m_s or pressure".into());
            }
            if let Some(speed) = change.inlet_speed_m_s {
                config.validate_speed(speed)?;
                config.inlet_speed_m_s = speed;
            }
            if let Some(mode) = change.pressure {
                config.pressure = mode;
                // Geometry and material never change during a replay. Validate each
                // pressure model once; every inlet change is checked independently.
                if !checked_modes.contains(&mode) {
                    config.validate()?;
                    checked_modes.push(mode);
                }
            }
            previous = change.step;
        }
        if self.batches.is_empty() {
            self.fill_default_batches();
        } else {
            let mut covered = 0u64;
            let mut events = self.changes.iter().peekable();
            for batch in &self.batches {
                if !(1..=MAX_BATCH).contains(&batch.count) || batch.repeats == 0 {
                    return Err(format!(
                        "replay batches require count 1..{MAX_BATCH} and positive repeats"
                    ));
                }
                let start = covered;
                let count = u64::from(batch.count);
                covered += count * u64::from(batch.repeats);
                if covered > u64::from(self.steps) {
                    return Err("replay batches exceed run length".into());
                }
                while let Some(change) = events.peek() {
                    let boundary = u64::from(change.step - 1);
                    if boundary >= covered {
                        break;
                    }
                    if !(boundary - start).is_multiple_of(count) {
                        return Err("a recorded batch crosses a control-change boundary".into());
                    }
                    events.next();
                }
            }
            if covered != u64::from(self.steps) {
                return Err("replay batch total must equal run length".into());
            }
        }
        Ok(self)
    }

    // Legacy schedules use up to eight steps and split at each control change.
    // Work is proportional to control changes even for billions of steps.
    fn fill_default_batches(&mut self) {
        let mut start = 0;
        for end in self.changes.iter().map(|c| c.step - 1).chain([self.steps]) {
            let len = end - start;
            for (count, repeats) in [(8, len / 8), (len % 8, 1)] {
                if count == 0 || repeats == 0 {
                    continue;
                }
                if let Some(last) = self.batches.last_mut().filter(|b| b.count == count) {
                    last.repeats += repeats;
                } else {
                    self.batches.push(Batch { count, repeats });
                }
            }
            start = end;
        }
    }
}

#[derive(Serialize)]
#[serde(transparent)]
pub struct ReplayPlan(Schedule);

impl ReplayPlan {
    pub fn from_case(case: FlowCase, steps: u32) -> Result<Self, String> {
        Schedule::from_case(case, steps).map(Self)
    }
    pub fn parse(text: &str) -> Result<Self, String> {
        if text.trim_start().starts_with('<') {
            return Schedule::parse(&crate::field_export::embedded_run(text)?).map(Self);
        }
        Schedule::parse(text).map(Self)
    }
    pub fn case(&self) -> &FlowCase {
        &self.0.case
    }
    pub fn steps(&self) -> u32 {
        self.0.steps
    }
    pub fn solver_revision(&self) -> Option<&str> {
        self.0.solver_revision.as_deref()
    }
    pub fn changes(&self) -> &[ControlChange] {
        &self.0.changes
    }
    pub fn batches(&self) -> &[Batch] {
        &self.0.batches
    }
    fn json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| e.to_string())
    }
}

/// @entry Validate an exported run independent of recorded results or GPU availability.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn parse_replay_json(text: &str) -> Result<String, String> {
    ReplayPlan::parse(text)?.json()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct ReplayCursor {
    plan: ReplayPlan,
    done: u32,
    change: usize,
    batch: usize,
    used: u32,
    speed: f32,
    pressure: Pressure,
}

impl ReplayCursor {
    pub fn new(plan: ReplayPlan) -> Self {
        Self {
            speed: plan.case().inlet_speed_m_s,
            pressure: plan.case().pressure,
            plan,
            done: 0,
            change: 0,
            batch: 0,
            used: 0,
        }
    }
    pub fn into_plan(self) -> ReplayPlan {
        self.plan
    }
    pub fn plan(&self) -> &ReplayPlan {
        &self.plan
    }
    pub fn pressure(&self) -> Pressure {
        self.pressure
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
impl ReplayCursor {
    pub fn from_json(text: &str) -> Result<ReplayCursor, String> {
        Ok(Self::new(ReplayPlan::parse(text)?))
    }
    pub fn canonical_json(&self) -> Result<String, String> {
        self.plan.json()
    }
    /// Advance to the next recorded batch and make its controls visible. Zero marks EOF.
    pub fn next_count(&mut self) -> u32 {
        let Some(batch) = self.plan.batches().get(self.batch) else {
            return 0;
        };
        if let Some(change) = self
            .plan
            .changes()
            .get(self.change)
            .filter(|c| c.step == self.done + 1)
        {
            if let Some(speed) = change.inlet_speed_m_s {
                self.speed = speed;
            }
            if let Some(mode) = change.pressure {
                self.pressure = mode;
            }
            self.change += 1;
        }
        self.done += batch.count;
        self.used += 1;
        if self.used == batch.repeats {
            self.batch += 1;
            self.used = 0;
        }
        batch.count
    }
    pub fn speed(&self) -> f32 {
        self.speed
    }
    pub fn mode(&self) -> String {
        match self.pressure {
            Pressure::Learned => "learned",
            Pressure::Baseline => "baseline",
            Pressure::Rbf => "rbf",
        }
        .into()
    }
}

impl crate::Solver {
    pub(crate) fn checked_snapshot_plan(&self, plan: ReplayPlan) -> Result<ReplayPlan, String> {
        if plan.steps() != self.step || plan.case() != &self.case {
            return Err("snapshot requires the accepted case and step count".into());
        }
        let mut cursor = ReplayCursor::new(plan);
        let mut hash = EMPTY_BATCH_HASH;
        loop {
            let count = cursor.next_count();
            if count == 0 {
                break;
            }
            hash = batch_hash(hash, count, cursor.speed(), cursor.pressure());
        }
        if hash != self.accepted_batches_hash {
            return Err("recorded controls or batches differ from the accepted field".into());
        }
        Ok(cursor.into_plan())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    #[test]
    fn canonical_plan_keeps_controls_and_discards_recorded_results() {
        let raw = json!({"format":REPLAY_FORMAT,"solver_revision":"older","case":FlowCase::default(),"steps":18,
            "changes":[{"step":5,"inlet_speed_m_s":0.75},{"step":13,"pressure":"baseline"}],
            "metrics":"ignored even when deliberately malformed","final":{"drag_n_per_m":"untrusted"}});
        let json = parse_replay_json(&raw.to_string()).unwrap();
        let plan: Value = serde_json::from_str(&json).unwrap();
        assert!(plan.get("metrics").is_none() && plan.get("final").is_none());
        assert_eq!(plan["solver_revision"], "older");
        assert_eq!(
            plan["batches"],
            json!([{"count":4,"repeats":1},{"count":8,"repeats":1},{"count":6,"repeats":1}])
        );
        let mut cursor = ReplayCursor::from_json(&json).unwrap();
        let mut rows = vec![];
        loop {
            let n = cursor.next_count();
            if n == 0 {
                break;
            }
            rows.push((n, cursor.speed(), cursor.pressure()));
        }
        assert_eq!(
            rows,
            [
                (4, 1., Pressure::Learned),
                (8, 0.75, Pressure::Learned),
                (6, 0.75, Pressure::Baseline)
            ]
        );
        assert_eq!(cursor.next_count(), 0);
    }
    #[test]
    fn zero_and_maximum_run_lengths_are_compact() {
        let mut cursor = ReplayCursor::new(ReplayPlan::from_case(FlowCase::default(), 0).unwrap());
        assert_eq!(cursor.next_count(), 0);
        let mut plan = ReplayPlan::from_case(FlowCase::default(), u32::MAX).unwrap();
        assert_eq!(plan.batches().len(), 2);
        plan.0.batches[0].count = u32::MAX;
        assert!(plan.0.validate().is_err());
    }
}
