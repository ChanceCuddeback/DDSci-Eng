//! Section 6.5 (Codes 6.4–6.6, Fig. 6.13): a deep convolutional network classifies
//! 28 × 28 images of the letters A, B and C (MATLAB's `lettersTrainSet` and
//! `lettersTestSet`, 1500 images each).
//!
//! Architecture of Code 6.5: 16 convolution filters of size 5 × 5 with `ReLU`
//! (24 × 24 × 16 feature maps), 2 × 2 max pooling with stride 2 (12 × 12 × 16 =
//! 2304), a fully connected layer to 3 outputs, softmax and cross-entropy. Training
//! follows MATLAB's `trainingOptions('sgdm')` defaults: SGD with momentum 0.9,
//! learning rate 0.01, mini-batches of 128, 30 epochs. Differences: weights are
//! Glorot-uniform (Keras' default) rather than MATLAB's, the data are reshuffled
//! every epoch (MATLAB's default shuffles once), and MATLAB's L2 regularization
//! of 10⁻⁴ is left out.
//!
//! The notebook (`CH06_SEC05_1_DeepCNN`) builds the same network in Keras with its
//! defaults: batches of 32 and learning rate 0.01; `--keras` uses those. The book
//! reports about 93% test accuracy; Keras runs of the notebook model give 88–92%
//! (3 seeds, `py/ch06_nn_reference.py --train`).
//!
//! Run: `cargo run --release -p ch06-nn --bin letters_cnn [-- --keras] [--seed N]`

use ch06_nn::{figure_path, image, load_letters};
use skeg_lab::Mat;
use skeg_lab::nn::{
    Activation, Conv2d, Dense, FitOptions, ImageShape, Layer, Loss, MaxPool2d, Rng, Sequential,
    Sgd, accuracy, argmax_columns, confusion_matrix, one_hot,
};
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let keras = args.iter().any(|a| a == "--keras");
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(0), |s| s.parse())?;

    let (x_train, y_train) = load_letters(false)?;
    let (x_test, y_test) = load_letters(true)?;
    let mut rng = Rng::seed_from_u64(seed);

    // Fig. 6.13: twenty random training images (Code 6.4).
    let mut montage = Figure::new(4, 5).panel_size(160, 160);
    for &k in &rng.permutation(1500)[..20] {
        let v: Vec<f64> = (0..784).map(|i| x_train[(i, k)]).collect();
        montage = montage.panel(ImagePlot::new(image(&v, 28, 28)).range(0.0, 1.0));
    }
    let path = figure_path("letters.png");
    montage.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 6.5.
    let input = ImageShape::new(1, 28, 28);
    let conv = Conv2d::new(input, 16, 5, Activation::Relu, &mut rng);
    let pool = MaxPool2d::new(conv.output_shape(), 2);
    let flat = pool.output_shape().len();
    let mut net = Sequential::new().with(conv).with(pool).with(Dense::new(
        flat,
        3,
        Activation::Softmax,
        &mut rng,
    ));
    println!(
        "network: conv 16@5x5 ReLU -> maxpool 2 -> dense {flat}->3 softmax, {} weights",
        net.num_params()
    );
    let t_train = one_hot(&y_train, 3);
    let opts = FitOptions {
        loss: Loss::CrossEntropy,
        epochs: 30,
        batch_size: Some(if keras { 32 } else { 128 }),
        shuffle: true,
        validation: None,
        patience: None,
    };
    let mut sgdm = Sgd::with_momentum(0.01, 0.9);
    let history = skeg_lab_examples::timed("training", || {
        net.fit(
            x_train.as_ref(),
            t_train.as_ref(),
            &opts,
            &mut sgdm,
            &mut rng,
        )
    })?;
    for (e, l) in history.train_loss.iter().enumerate().step_by(5) {
        println!("  epoch {:2}: cross-entropy {l:.4}", e + 1);
    }

    // Code 6.6.
    let pred = argmax_columns(net.predict(x_test.as_ref()).as_ref());
    let acc = accuracy(&pred, &y_test);
    let train_acc = accuracy(
        &argmax_columns(net.predict(x_train.as_ref()).as_ref()),
        &y_train,
    );
    println!(
        "accuracy: training {:.2}%, test {:.2}% (book: about 93%)",
        100.0 * train_acc,
        100.0 * acc
    );
    println!("test confusion matrix (rows: predicted A, B, C; columns: true A, B, C):");
    for row in confusion_matrix(&pred, &y_test, 3) {
        println!("  {row:?}");
    }

    let epochs: Vec<f64> = (1..=history.train_loss.len()).map(|k| k as f64).collect();
    let curve = LinePlot::new()
        .title(format!("Training loss (test accuracy {:.1}%)", 100.0 * acc))
        .x_label("epoch")
        .y_label("cross-entropy")
        .log_y(true)
        .series(Series::line(&epochs, &history.train_loss).width(2));
    let path = figure_path("letters_training.png");
    Figure::new(1, 1)
        .panel_size(700, 460)
        .panel(curve)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // The 16 learned 5 × 5 filters.
    let Layer::Conv2d(conv) = &net.layers()[0] else {
        unreachable!("first layer is the convolution")
    };
    let mut filters = Figure::new(2, 8).panel_size(130, 130);
    for f in 0..conv.filters() {
        let k: Mat = conv.kernel_matrix(f, 0);
        filters = filters.panel(
            ImagePlot::new(k)
                .colormap(Colormap::RdBu)
                .symmetric()
                .title(format!("{}", f + 1)),
        );
    }
    let path = figure_path("letters_filters.png");
    filters.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
