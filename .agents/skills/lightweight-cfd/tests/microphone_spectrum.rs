use lightweight_cfd::pressure_welch_psd;

#[test]
fn calibrated_tone_integrates_to_its_mean_square_across_overlapping_windows() {
    let sample_rate = 6400.;
    let trace: Vec<_> = (0..6400)
        .map(|n| 10. + 2. * (std::f64::consts::TAU * 812.5 * f64::from(n) / sample_rate).sin())
        .collect();
    let psd = pressure_welch_psd(&trace, sample_rate, 1024).unwrap();
    let peak = (0..psd.len())
        .max_by(|&i, &j| psd[i].total_cmp(&psd[j]))
        .unwrap();
    assert_eq!(peak as f64 * 6.25, 812.5);
    assert!((psd.iter().sum::<f64>() * 6.25 - 2.).abs() < 1e-10);
    assert!(pressure_welch_psd(&trace, sample_rate, 1000).is_err());
}
