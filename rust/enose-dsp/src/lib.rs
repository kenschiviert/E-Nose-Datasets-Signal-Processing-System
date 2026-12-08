use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn moving_average(values: Vec<f64>, length: usize) -> PyResult<Vec<f64>> {
    if length == 0 {
        return Err(PyValueError::new_err("length must be positive"));
    }
    if values.is_empty() {
        return Ok(Vec::new());
    }

    let half = length / 2;
    let mut output = Vec::with_capacity(values.len());
    for index in 0..values.len() {
        let mut sum = 0.0;
        for offset in 0..length {
            let position = index as isize + offset as isize - half as isize;
            let padded = if position < 0 {
                values[0]
            } else if position >= values.len() as isize {
                values[values.len() - 1]
            } else {
                values[position as usize]
            };
            sum += padded;
        }
        output.push(sum / length as f64);
    }
    Ok(output)
}

#[pyfunction]
fn median_filter(values: Vec<f64>, size: usize) -> PyResult<Vec<f64>> {
    if size == 0 || size % 2 == 0 {
        return Err(PyValueError::new_err("size must be positive and odd"));
    }
    if values.is_empty() {
        return Ok(Vec::new());
    }

    let half = size / 2;
    let mut output = Vec::with_capacity(values.len());
    for index in 0..values.len() {
        let mut window = Vec::with_capacity(size);
        for offset in 0..size {
            let position = index as isize + offset as isize - half as isize;
            let padded = if position < 0 {
                values[0]
            } else if position >= values.len() as isize {
                values[values.len() - 1]
            } else {
                values[position as usize]
            };
            window.push(padded);
        }
        window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        output.push(window[half]);
    }
    Ok(output)
}

#[pyfunction]
fn gaussian_kernel(length: usize, sigma: f64) -> PyResult<Vec<f64>> {
    if length == 0 {
        return Err(PyValueError::new_err("length must be positive"));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(PyValueError::new_err("sigma must be positive and finite"));
    }

    let center = (length - 1) as f64 / 2.0;
    let mut kernel = Vec::with_capacity(length);
    let mut sum = 0.0;
    for index in 0..length {
        let position = index as f64 - center;
        let value = (-0.5 * (position / sigma).powi(2)).exp();
        kernel.push(value);
        sum += value;
    }
    for value in &mut kernel {
        *value /= sum;
    }
    Ok(kernel)
}

#[pyfunction]
fn first_order_compensation(values: Vec<f64>, tau: f64, dt: f64) -> PyResult<Vec<f64>> {
    if values.len() < 2 {
        return Err(PyValueError::new_err("values must contain at least two samples"));
    }
    if !tau.is_finite() || tau < 0.0 {
        return Err(PyValueError::new_err("tau must be non-negative and finite"));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(PyValueError::new_err("dt must be positive and finite"));
    }

    let mut derivative = vec![0.0; values.len()];
    derivative[0] = (values[1] - values[0]) / dt;
    for index in 1..values.len() - 1 {
        derivative[index] = (values[index + 1] - values[index - 1]) / (2.0 * dt);
    }
    let last = values.len() - 1;
    derivative[last] = (values[last] - values[last - 1]) / dt;

    Ok(values
        .iter()
        .zip(derivative.iter())
        .map(|(value, slope)| value + tau * slope)
        .collect())
}

#[pymodule]
fn enose_dsp_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(moving_average, module)?)?;
    module.add_function(wrap_pyfunction!(median_filter, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(first_order_compensation, module)?)?;
    Ok(())
}
