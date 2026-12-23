//! Shared setup for the Chapter 5 examples: the book's datasets (Fisher irises,
//! dogs and cats in pixel and wavelet space), their SVD features, the synthetic
//! two-ellipse data of Secs. 5.3–5.4, and plotting helpers (scatter colors,
//! contours, wireframes, dendrograms).

use anyhow::Context;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;
use skeg_lab::Mat;
use skeg_lab::MatRef;
use skeg_lab::classify::Dendrogram;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::decomp::Svd;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Colormap, LinePlot, Series, Series3d};

/// The book's green (dogs, setosa, class 1).
pub const GREEN: RGBColor = RGBColor(0, 255, 51);
/// The book's magenta (cats, versicolor, class 2).
pub const MAGENTA: RGBColor = RGBColor(230, 0, 255);
/// Orange (virginica) as in the Ch 5 notebooks.
pub const ORANGE: RGBColor = RGBColor(255, 163, 25);
/// Light gray for unlabeled points.
pub const GRAY: RGBColor = RGBColor(190, 190, 190);
/// Red as in `'ro'`.
pub const RED: RGBColor = RGBColor(220, 30, 30);
/// Blue as in `'bo'`.
pub const BLUE: RGBColor = RGBColor(30, 60, 220);
/// Black.
pub const BLACK: RGBColor = RGBColor(0, 0, 0);

/// `output/ch05/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch05", name)
}

/// Seeded RNG, so every run draws the same random data.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// `n` standard normal draws (`randn(n, 1)`).
pub fn randn(rng: &mut StdRng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| rng.sample::<f64, _>(StandardNormal))
        .collect()
}

/// Seed from the first command-line argument, or `default`.
pub fn seed_arg(default: u64) -> anyhow::Result<u64> {
    std::env::args().nth(1).map_or(Ok(default), |s| {
        s.parse().context("seed must be an integer")
    })
}

/// Fisher's iris measurements (`meas`, `150 × 4`: sepal length, sepal width, petal
/// length, petal width in cm). Rows 0–49 are setosa, 50–99 versicolor, 100–149
/// virginica.
pub fn load_iris() -> anyhow::Result<Mat> {
    let path = skeg_lab_examples::data_path("fisheriris.mat");
    Ok(load_mat(&path)
        .with_context(|| format!("{} (run `git submodule update --init`)", path.display()))?
        .matrix("meas")?)
}

/// Iris species as class indices 0, 1, 2.
pub fn iris_species() -> Vec<usize> {
    (0..150).map(|i| i / 50).collect()
}

/// Load one variable of a book `.mat` file.
fn load_var(file: &str, var: &str) -> anyhow::Result<Mat> {
    let path = skeg_lab_examples::data_path(file);
    Ok(load_mat(&path)
        .with_context(|| format!("{} (run `git submodule update --init`)", path.display()))?
        .matrix(var)?)
}

/// `[dog cat]`: 80 dogs then 80 cats, one 64 × 64 image per column (`4096 × 160`).
pub fn load_dogs_cats() -> anyhow::Result<Mat> {
    let dog = load_var("dogData.mat", "dog")?;
    let cat = load_var("catData.mat", "cat")?;
    Ok(skeg_lab::core::linalg::hstack(&[
        dog.as_ref(),
        cat.as_ref(),
    ]))
}

/// `[dog_wave cat_wave]`: the same images after a wavelet transform, 32 × 32
/// coefficients per column (`1024 × 160`).
pub fn load_dogs_cats_wavelet() -> anyhow::Result<Mat> {
    let dog = load_var("dogData_w.mat", "dog_wave")?;
    let cat = load_var("catData_w.mat", "cat_wave")?;
    Ok(skeg_lab::core::linalg::hstack(&[
        dog.as_ref(),
        cat.as_ref(),
    ]))
}

/// `svd(CD − mean(CD(:)), 'econ')` (Codes 5.2–5.3): the *scalar* mean of all
/// entries is subtracted, not the mean image. Signs follow [`orient_dogs_low`].
pub fn features(cd: MatRef<'_>) -> anyhow::Result<Svd> {
    let n = (cd.nrows() * cd.ncols()) as f64;
    let mean = skeg_lab::core::linalg::entries(cd).sum::<f64>() / n;
    let centered = Mat::from_fn(cd.nrows(), cd.ncols(), |i, j| cd[(i, j)] - mean);
    let mut svd = Svd::new(centered.as_ref())?;
    orient_dogs_low(&mut svd, 80);
    Ok(svd)
}

/// Fix the arbitrary sign of each singular pair `(u_k, v_k)` so that the first
/// `n_dogs` images (the dogs) have a lower mean loading than the rest (the cats).
///
/// LAPACK (MATLAB, NumPy) and faer pick different signs, and no simple rule
/// reproduces LAPACK's for all modes. This one follows the caption of Fig. 5.3
/// ("cats generally add these two dominant modes … dogs tend to subtract") and
/// reproduces the signs of the book's dog/cat thresholds (Fig. 5.26: dogs are
/// `x2 < 0.049`, `x4 < 0.0199`), which NumPy happens to share for modes 2 and 4.
pub fn orient_dogs_low(svd: &mut Svd, n_dogs: usize) {
    let m = svd.v.nrows();
    for k in 0..svd.s.len() {
        let dogs = (0..n_dogs).map(|i| svd.v[(i, k)]).sum::<f64>() / n_dogs as f64;
        let cats = (n_dogs..m).map(|i| svd.v[(i, k)]).sum::<f64>() / (m - n_dogs) as f64;
        if dogs > cats {
            svd.u.col_mut(k).iter_mut().for_each(|x| *x = -*x);
            svd.v.col_mut(k).iter_mut().for_each(|x| *x = -*x);
        }
    }
}

/// The 1994 census extract of Code 5.17, one-hot encoded like the notebook's
/// `pd.get_dummies`.
#[derive(Clone, Debug)]
pub struct Census {
    /// Inputs, one row per person: the numeric variables (`age`, `education_num`,
    /// `capital_gain`, `capital_loss`, `hours_per_week`) first, then one 0/1 column
    /// per category of `workClass`, `marital_status`, `race` and `sex` (categories
    /// sorted).
    pub x: Mat,
    /// 1 if the salary is `>50K`, else 0.
    pub y: Vec<usize>,
    /// Column names of `x` (`workClass_Private`, …).
    pub columns: Vec<String>,
    /// The nine input variables in the book's order, with the columns of `x`
    /// that encode each.
    pub variables: Vec<(String, Vec<usize>)>,
}

/// Load `census1994.csv` (Code 5.17's `adultdata`).
pub fn load_census() -> anyhow::Result<Census> {
    const NUMERIC: [&str; 5] = [
        "age",
        "education_num",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
    ];
    const CATEGORICAL: [&str; 4] = ["workClass", "marital_status", "race", "sex"];
    const BOOK_ORDER: [&str; 9] = [
        "age",
        "workClass",
        "education_num",
        "marital_status",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
    ];
    let path = skeg_lab_examples::data_path("census1994.csv");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("{} (run `git submodule update --init`)", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .context("empty census file")?
        .split(',')
        .map(str::trim)
        .collect();
    let pos = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .with_context(|| format!("no column {name}"))
    };
    let rows: Vec<Vec<&str>> = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(str::trim).collect())
        .collect();
    let mut columns: Vec<String> = NUMERIC.iter().map(|s| (*s).to_string()).collect();
    let mut cat_levels = Vec::new();
    for name in CATEGORICAL {
        let p = pos(name)?;
        let mut levels: Vec<&str> = rows.iter().map(|r| r[p]).collect();
        levels.sort_unstable();
        levels.dedup();
        columns.extend(levels.iter().map(|l| format!("{name}_{l}")));
        cat_levels.push((p, levels));
    }
    let num_pos = NUMERIC
        .iter()
        .map(|n| pos(n))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut x = Mat::zeros(rows.len(), columns.len());
    for (i, r) in rows.iter().enumerate() {
        for (j, &p) in num_pos.iter().enumerate() {
            x[(i, j)] = r[p].parse().with_context(|| format!("row {i}: {}", r[p]))?;
        }
        let mut offset = NUMERIC.len();
        for (p, levels) in &cat_levels {
            let k = levels.iter().position(|l| *l == r[*p]).unwrap_or(0);
            x[(i, offset + k)] = 1.0;
            offset += levels.len();
        }
    }
    let sp = pos("salary")?;
    let y = rows.iter().map(|r| usize::from(r[sp] == ">50K")).collect();
    let variables = BOOK_ORDER
        .iter()
        .map(|v| {
            let cols = columns
                .iter()
                .enumerate()
                .filter(|(_, c)| *c == v || c.starts_with(&format!("{v}_")))
                .map(|(i, _)| i)
                .collect();
            ((*v).to_string(), cols)
        })
        .collect();
    Ok(Census {
        x,
        y,
        columns,
        variables,
    })
}

/// Columns `cols` (0-based) of `v`, for the rows `rows`.
pub fn select(v: MatRef<'_>, rows: &[usize], cols: &[usize]) -> Mat {
    Mat::from_fn(rows.len(), cols.len(), |i, j| v[(rows[i], cols[j])])
}

/// The book's split (Codes 5.11, 5.14, 5.16): train on dogs 1–60 and cats 81–140,
/// test on dogs 61–80 and cats 141–160, using the feature columns `cols` of `v`
/// (0-based: the book's `2:2:4` is `[1, 3]`). Labels: dog = 1, cat = 0.
pub fn dog_cat_split(v: MatRef<'_>, cols: &[usize]) -> (Mat, Vec<usize>, Mat, Vec<usize>) {
    let train: Vec<usize> = (0..60).chain(80..140).collect();
    let test: Vec<usize> = (60..80).chain(140..160).collect();
    let label = |i: &usize| usize::from(*i < 80);
    (
        select(v, &train, cols),
        train.iter().map(label).collect(),
        select(v, &test, cols),
        test.iter().map(label).collect(),
    )
}

/// A column of length `side²` as a `side × side` image, filled column by column
/// like MATLAB's `reshape(x, side, side)`.
pub fn column_image(col: impl IntoIterator<Item = f64>, side: usize) -> Mat {
    let v: Vec<f64> = col.into_iter().collect();
    Mat::from_fn(side, side, |i, j| v[i + j * side])
}

/// MATLAB's `hot` colormap (black, red, yellow, white).
pub fn hot() -> Colormap {
    let rgb = Mat::from_fn(256, 3, |i, c| {
        let t = i as f64 / 255.0;
        let (start, width) = [(0.0, 0.365), (0.365, 0.381), (0.746, 0.254)][c];
        ((t - start) / width).clamp(0.0, 1.0)
    });
    Colormap::listed(rgb.as_ref())
}

/// Scatter series of the points `(x, y)` in one color.
pub fn dots(x: &[f64], y: &[f64], color: RGBColor, size: u32) -> Series {
    Series::points(x, y).color(color).width(size)
}

/// The points of `(x, y)` inside the box `xr × yr` (plotters draws points outside
/// a fixed axis range on the border instead of dropping them).
pub fn clip(x: &[f64], y: &[f64], xr: (f64, f64), yr: (f64, f64)) -> (Vec<f64>, Vec<f64>) {
    x.iter()
        .zip(y)
        .filter(|&(&a, &b)| a >= xr.0 && a <= xr.1 && b >= yr.0 && b <= yr.1)
        .map(|(&a, &b)| (a, b))
        .unzip()
}

/// Column `j` of a matrix as a vector.
pub fn col(m: MatRef<'_>, j: usize) -> Vec<f64> {
    m.col(j).iter().copied().collect()
}

/// Code 5.5 (also Sec. 5.4): two Gaussian ellipses of `n1 + n2` points each, the
/// first centered at the origin with standard deviations (1, 0.5), the second at
/// (1, −2) with (1, 0.2), rotated by π/4. Returns `(x, y, x3, y3)`.
pub fn two_ellipses(rng: &mut StdRng, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let x = randn(rng, n);
    let y: Vec<f64> = randn(rng, n).iter().map(|v| 0.5 * v).collect();
    let x2: Vec<f64> = randn(rng, n).iter().map(|v| v + 1.0).collect();
    let y2: Vec<f64> = randn(rng, n).iter().map(|v| 0.2 * v - 2.0).collect();
    let (c, s) = (
        std::f64::consts::FRAC_PI_4.cos(),
        std::f64::consts::FRAC_PI_4.sin(),
    );
    let x3 = x2.iter().zip(&y2).map(|(a, b)| c * a - s * b).collect();
    let y3 = x2.iter().zip(&y2).map(|(a, b)| s * a + c * b).collect();
    (x, y, x3, y3)
}

/// Stack `(x, y)` columns into an `n × 2` matrix.
pub fn xy(x: &[f64], y: &[f64]) -> Mat {
    Mat::from_fn(x.len(), 2, |i, j| if j == 0 { x[i] } else { y[i] })
}

/// Line segments of the contour `z = level` by marching squares. `z` is sampled on
/// the grid `z[(i, j)] = f(xs[j], ys[i])` (a `meshgrid` layout).
pub fn contour_segments(xs: &[f64], ys: &[f64], z: MatRef<'_>, level: f64) -> Vec<[(f64, f64); 2]> {
    let mut out = Vec::new();
    let lerp = |p: (f64, f64), q: (f64, f64), a: f64, b: f64| {
        let t = (level - a) / (b - a);
        (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1))
    };
    for i in 0..ys.len() - 1 {
        for j in 0..xs.len() - 1 {
            // Corners counter-clockwise from bottom-left.
            let c = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)];
            let v: Vec<f64> = c.iter().map(|&(a, b)| z[(b, a)]).collect();
            let p: Vec<(f64, f64)> = c.iter().map(|&(a, b)| (xs[a], ys[b])).collect();
            let mut cuts = Vec::new();
            for e in 0..4 {
                let (a, b) = (e, (e + 1) % 4);
                if (v[a] < level) != (v[b] < level) {
                    cuts.push(lerp(p[a], p[b], v[a], v[b]));
                }
            }
            if cuts.len() == 2 {
                out.push([cuts[0], cuts[1]]);
            } else if cuts.len() == 4 {
                out.push([cuts[0], cuts[1]]);
                out.push([cuts[2], cuts[3]]);
            }
        }
    }
    out
}

/// Add contour segments to a plot as short black line pieces.
pub fn with_contour(mut plot: LinePlot, segs: &[[(f64, f64); 2]], color: RGBColor) -> LinePlot {
    for s in segs {
        plot = plot.series(
            Series::line(&[s[0].0, s[1].0], &[s[0].1, s[1].1])
                .color(color)
                .width(2),
        );
    }
    plot
}

/// Wireframe of `z` over the `meshgrid` of `xs`, `ys`: every `step`-th grid line in
/// each direction (MATLAB's `mesh` / matplotlib's `plot_wireframe`).
pub fn wireframe(xs: &[f64], ys: &[f64], z: MatRef<'_>, step: usize) -> Vec<Series3d> {
    let mut out = Vec::new();
    for i in (0..ys.len()).step_by(step) {
        let zz: Vec<f64> = (0..xs.len()).map(|j| z[(i, j)]).collect();
        out.push(Series3d::line(xs, &vec![ys[i]; xs.len()], &zz).color(BLACK));
    }
    for j in (0..xs.len()).step_by(step) {
        let zz: Vec<f64> = (0..ys.len()).map(|i| z[(i, j)]).collect();
        out.push(Series3d::line(&vec![xs[j]; ys.len()], ys, &zz).color(BLACK));
    }
    out
}

/// Colors cycled for dendrogram clusters below the threshold (matplotlib's
/// `C1 … C9`).
const TAB10: [RGBColor; 9] = [
    RGBColor(255, 127, 14),
    RGBColor(44, 160, 44),
    RGBColor(214, 39, 40),
    RGBColor(148, 103, 189),
    RGBColor(140, 86, 75),
    RGBColor(227, 119, 194),
    RGBColor(127, 127, 127),
    RGBColor(188, 189, 34),
    RGBColor(23, 190, 207),
];

/// Draw a dendrogram: one `⊓` per merge, colored by cluster below the threshold
/// and blue above it (SciPy's default look).
pub fn dendrogram_plot(dn: &Dendrogram) -> LinePlot {
    let mut plot = LinePlot::new();
    for ((ic, dc), c) in dn.icoord.iter().zip(&dn.dcoord).zip(&dn.colors) {
        let color = c.map_or(RGBColor(31, 119, 180), |k| TAB10[k % TAB10.len()]);
        plot = plot.series(Series::line(ic, dc).color(color).width(2));
    }
    let n = dn.leaves.len() as f64;
    plot.x_range(0.0, 10.0 * n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_of_a_plane() {
        let xs = [0.0, 1.0, 2.0];
        let ys = [0.0, 1.0];
        let z = Mat::from_fn(2, 3, |_, j| xs[j]);
        let segs = contour_segments(&xs, &ys, z.as_ref(), 0.5);
        assert_eq!(segs.len(), 1);
        assert!((segs[0][0].0 - 0.5).abs() < 1e-15 && (segs[0][1].0 - 0.5).abs() < 1e-15);
    }

    #[expect(clippy::float_cmp, reason = "small integers are exact")]
    #[test]
    fn column_image_is_column_major() {
        let m = column_image((0..4).map(f64::from), 2);
        assert_eq!(m[(1, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
    }
}
