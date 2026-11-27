# Handwritten Digit Generation with a Conditional Generative Adversarial Network

**Iancu C. Valentin**
Master's programme, Faculty of Automation, Computers and Electronics
University of Craiova
Course: Multi-Agent Learning — project topic 25

---

## 1. Introduction

Most neural networks used in practice are discriminative: given an image of a handwritten
digit, a classifier estimates `p(y|x)` over the ten possible labels and returns the most
likely one. A generative model answers the opposite question. It estimates the distribution
`p(x)` of the images themselves, and once that distribution is available it can be sampled,
producing images that were never in the training set but are plausible members of the same
population.

Generative adversarial networks (GANs), introduced by Goodfellow et al. [1], approach this
problem without ever writing down `p(x)` explicitly. Two networks are trained
simultaneously and in opposition. The *generator* maps a vector of random noise to an
image. The *discriminator* receives an image and estimates whether it came from the
training set or from the generator. The generator is never shown a target image to copy;
its only training signal is the discriminator's judgement, and its objective is to make
that judgement wrong. As the generator improves, the discriminator is retrained on the
improved fakes, so the criterion the generator is optimising against is itself changing
during training. This is what distinguishes GAN training from ordinary supervised
learning, and it is also the source of most of its practical difficulties.

A GAN trained on MNIST in its original form produces a digit on every sample, but which
digit is produced cannot be controlled. The latent noise vector determines the output, and
the correspondence between regions of the latent space and digit classes is learned
implicitly and is not known to the user. For a generative model to be useful as a data
source — for augmenting a training set, for synthesising examples of a rare class, or
simply for demonstrating that the model has learned class structure rather than an average
of all classes — generation must be controllable. Conditional GANs (cGANs), proposed by
Mirza and Osindero [2], obtain this control by supplying the class label as an additional
input to both networks. The generator is then asked to produce an image of a specified
digit, and the discriminator judges whether an image is real *and* consistent with the
label it was given.

This project implements and evaluates a conditional GAN that generates images of
handwritten digits on demand, trained on the MNIST database [6]. The work is structured as
an incremental comparison rather than a single model: four models are trained, each one
differing from the previous by a single change, so that the effect of each modification can
be attributed. The first is an unconditional GAN with fully connected networks, serving as
a baseline. The second adds label conditioning, making it a cGAN. The third replaces the
fully connected architecture with a convolutional one following the DCGAN guidelines [3].
The fourth adds one-sided label smoothing to the discriminator [4] as a training
stabilisation measure.

All four models are evaluated quantitatively with the Fréchet Inception Distance (FID) [5],
which compares the statistics of generated and real images in the feature space of a
pretrained InceptionV3 network [9], and qualitatively through sample grids. For the three
conditional models an additional measure is reported, which the unconditional baseline
cannot be given: conditioning accuracy, defined as the proportion of generated samples
whose digit, as judged by an independently trained MNIST classifier, matches the label that
was requested. FID measures whether the generated images look like handwritten digits;
conditioning accuracy measures whether the model produces the digit it was asked for. A
model can score well on the first and poorly on the second, and the two together are
therefore more informative than either alone.

The contributions of this work are the following. First, the starting point indicated for
this topic [8] is a 2017 tutorial written against Keras 1 and TensorFlow 1; it is ported to
Keras 3 and the required modifications are documented. Second, FID is implemented directly
in Keras rather than taken from an existing library, which makes the metric's definition
explicit and auditable. Third, the four-model comparison isolates the contribution of
conditioning, of convolutional architecture and of label smoothing on a common experimental
setup, with a fixed random seed and identical hyperparameters wherever the change under
study does not require otherwise.

The remainder of the report is organised as follows. Section 2 presents the deep learning
methodology: the adversarial objective, its conditional form, the architectural and
stabilisation techniques used, and the evaluation metrics. Section 3 describes the software
design and the implementation. Section 4 describes the dataset and its preprocessing.
Section 5 reports the experiments and the comparative results. Section 6 concludes.

## 2. Deep Learning Methodology

### 2.1 Generative adversarial networks

A GAN consists of two differentiable functions trained against each other [1]. The
generator `G(z; theta_g)` maps a noise vector `z`, drawn from a fixed prior `p_z` (here a
100-dimensional standard normal distribution), to the data space. The discriminator
`D(x; theta_d)` maps a point in the data space to a scalar in `(0, 1)` interpreted as the
probability that `x` is real. The two are trained on the two-player minimax objective

```
min_G max_D V(D, G) = E_{x ~ p_data} [log D(x)] + E_{z ~ p_z} [log (1 - D(G(z)))]
```

The discriminator maximises `V` by assigning high values to real samples and low values to
generated ones. The generator minimises `V`, which it can only influence through the second
term, by producing samples the discriminator assigns high values to.

Two theoretical results from [1] motivate the construction. For a fixed generator, the
optimal discriminator is

```
D*(x) = p_data(x) / (p_data(x) + p_g(x))
```

where `p_g` is the distribution induced by the generator. Substituting `D*` back into `V`
shows that the generator is then minimising

```
V(D*, G) = -log 4 + 2 * JSD(p_data || p_g)
```

where `JSD` is the Jensen–Shannon divergence. Since the JSD is non-negative and zero only
when the two distributions coincide, the global optimum of the game is `p_g = p_data`: at
convergence the generator reproduces the data distribution and the discriminator outputs
`0.5` everywhere, being unable to do better than guessing.

In practice this result describes the ideal rather than the observed behaviour, for two
reasons. The first is that the discriminator is not trained to optimality between generator
updates; both networks take one gradient step per batch, so the generator is always
optimising against an approximation. The second is more fundamental. When `p_g` and
`p_data` have supports that do not overlap — which is the normal situation early in
training, since both are concentrated on low-dimensional manifolds in a 784-dimensional
space — the JSD is constant and its gradient with respect to the generator's parameters
vanishes [17]. The same effect appears whenever the discriminator becomes too accurate: it
pushes `D(G(z))` towards zero, the term `log(1 - D(G(z)))` saturates, and the generator
stops receiving a usable gradient. Goodfellow et al. [1] address this by replacing the
generator's objective with the *non-saturating* form, maximising `log D(G(z))` instead of
minimising `log(1 - D(G(z)))`. The two share the same fixed point but the non-saturating
form provides strong gradients precisely where the original one provides none, and it is
the form used in this work.

The second characteristic failure mode is mode collapse [18]. Nothing in the objective
requires the generator to cover the whole data distribution, and a generator that produces
a single convincing image fools a discriminator that evaluates samples one at a time. On
MNIST this is directly observable, the sample grid showing the same two or three digit
shapes repeatedly, and it is detected by FID, which compares distributions rather than
individual samples and therefore penalises missing modes.

### 2.2 Conditional generative adversarial networks

The unconditional objective contains no mechanism for requesting a particular output.
Mirza and Osindero [2] extend the formulation by conditioning both networks on auxiliary
information `y`, which in this case is the digit class. The objective becomes

```
min_G max_D V(D, G) = E_{x ~ p_data} [log D(x | y)] + E_{z ~ p_z} [log (1 - D(G(z | y)))]
```

The generator receives the pair `(z, y)` and must produce an image of class `y`; the
discriminator receives the pair `(x, y)` and must decide whether `x` is a real image of
class `y`. The change in the discriminator's task is what makes the mechanism work. If the
label were given only to the generator, the generator could ignore it, since nothing in the
discriminator's judgement would depend on the correspondence between label and image. By
conditioning the discriminator as well, a generated image that is a plausible digit but the
wrong digit becomes rejectable, and the generator is forced to use the label.

Two details of the conditioning determine the implementation. The label is categorical and
must be given a continuous representation; this work uses a learned embedding, which maps
each of the ten classes to a trainable vector, rather than a fixed one-hot encoding as in
[2]. The embedding is then combined with the other input — concatenated with the noise
vector in the generator, and projected to the spatial dimensions of the image and
concatenated as an additional channel in the convolutional discriminator. The second detail
is that the label passed to the discriminator must be the *true* label for real images and
the *requested* label for generated ones, so that the discriminator learns the
label–image correspondence from the real data and applies it to the fakes.

An alternative scheme is the auxiliary classifier GAN [16], in which the discriminator is
not given the label but is given a second output head that predicts it, with the
classification loss added to the adversarial one. This work uses the formulation of [2],
and treats [16] as a point of comparison in the discussion rather than as an implemented
variant.

### 2.3 Convolutional architecture

Fully connected networks ignore the spatial structure of images: every pixel is an
independent input, and the fact that neighbouring pixels are correlated has to be learned
from scratch. Radford et al. [3] establish a set of architectural choices for convolutional
GANs that are stable in practice, and these are adopted for the third and fourth models.
Pooling layers are replaced by strided convolutions in the discriminator and by transposed
convolutions (`Conv2DTranspose`) in the generator, so that both downsampling and upsampling
are learned. Fully connected hidden layers are removed: the generator begins with a single
dense projection from the latent vector to a small spatial feature map, and the
discriminator ends with a single dense unit. Batch normalization [12] is applied in both
networks to keep activation statistics stable across layers. The generator uses ReLU
internally and `tanh` at the output; the discriminator uses LeakyReLU [13], which unlike
ReLU passes a small gradient for negative inputs and so does not stop propagating
information through inactive units. Both networks are optimised with Adam [11] with a
learning rate of `2e-4` and `beta_1 = 0.5`, the reduced first-moment decay being the value
reported in [3] as necessary for stable training.

The `tanh` output has a consequence for the data: it produces values in `[-1, 1]`, so the
real images must be rescaled to the same interval. Leaving them in `[0, 1]` would allow the
discriminator to separate real from generated samples by their range alone, which is a
perfect solution to its task that carries no information about image content, and training
would not progress.

### 2.4 Training stabilisation through label smoothing

The discriminator is trained as a binary classifier with targets `1` for real samples and
`0` for generated ones. Salimans et al. [4] observe that a classifier trained on such
targets is encouraged to produce extreme outputs, and extreme outputs are the regime in
which the generator's gradient is weakest. One-sided label smoothing replaces the positive
target with a value below one — `0.9` in this work — while leaving the negative target at
`0`. The discriminator is thereby prevented from becoming arbitrarily confident on real
data, the margin between the two classes stays finite, and the gradient passed to the
generator remains informative for longer.

The asymmetry is deliberate and is the reason the technique is called one-sided. Smoothing
the negative target as well would give the discriminator a positive target value in regions
where only generated data lies, so a region of high generator density with no real data
would no longer be penalised, and the incentive to move away from it would disappear [4].
In the fourth model only the real target is smoothed.

### 2.5 Evaluation

Generative models cannot be evaluated by the criterion used for discriminative ones. There
is no ground truth to compare a generated image against, and the adversarial losses are not
usable as a measure of quality: because both networks improve together, a generator loss
that decreases may indicate a better generator or merely a weaker discriminator. The loss
curves are therefore reported in Section 5 as diagnostics of training dynamics, not as
performance figures.

The primary metric is the Fréchet Inception Distance [5]. A sample of real images and a
sample of generated images are passed through an InceptionV3 network [9] pretrained on
ImageNet, and the activations of its final pooling layer are collected, giving a
2048-dimensional feature vector per image. Each set of features is summarised by its mean
vector and covariance matrix, under the assumption that the features are multivariate
Gaussian, and the two Gaussians are compared with the Fréchet distance [10]:

```
FID = || mu_r - mu_g ||^2 + Tr( Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^{1/2} )
```

The first term measures the displacement between the two feature distributions and the
second their difference in shape and spread. The value is zero when the two distributions
coincide and increases as they diverge, so lower is better. Because the comparison is
between distributions, FID responds to both sample quality and sample diversity: a
generator suffering from mode collapse produces a feature covariance much narrower than the
real one and is penalised by the trace term even if each individual image is convincing.

Two limitations bear on the interpretation of the results. FID depends on the number of
samples used, decreasing as the sample count grows, so the same number is used for every
model and is stated with the results. It also depends on the feature extractor, which was
trained on natural colour images rather than grayscale digits, so the absolute values are
not comparable with FID figures reported on other datasets; only the comparison between the
four models trained here is meaningful.

The secondary metric, applicable to the conditional models only, is conditioning accuracy.
A convolutional classifier is trained separately on the MNIST training set and then used to
label a balanced set of generated images; conditioning accuracy is the proportion of those
images assigned to the class that was requested from the generator. The measure is bounded
above by the classifier's own accuracy, which is reported alongside it, and is also broken
down per digit, since a model may condition reliably on most classes and fail on one.

## 3. Software Design and Implementation



## 4. Dataset



## 5. Experiments and Results



## 6. Conclusion



## 7. References

**[1]** Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S.,
Courville, A., Bengio, Y. (2014). *Generative Adversarial Nets*. Advances in Neural
Information Processing Systems 27, pp. 2672–2680. arXiv:1406.2661.

**[2]** Mirza, M., Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
arXiv:1411.1784.

**[3]** Radford, A., Metz, L., Chintala, S. (2016). *Unsupervised Representation Learning
with Deep Convolutional Generative Adversarial Networks*. International Conference on
Learning Representations. arXiv:1511.06434.

**[4]** Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., Chen, X. (2016).
*Improved Techniques for Training GANs*. Advances in Neural Information Processing
Systems 29, pp. 2234–2242. arXiv:1606.03498.

**[5]** Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S. (2017).
*GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*.
Advances in Neural Information Processing Systems 30, pp. 6626–6637. arXiv:1706.08500.

**[6]** LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). *Gradient-Based Learning
Applied to Document Recognition*. Proceedings of the IEEE, 86(11), pp. 2278–2324.

**[7]** *MNIST in CSV*. Kaggle. https://www.kaggle.com/datasets/oddpony/mnist-in-csv

**[8]** Atienza, R. (2017). *GAN by Example using Keras in Python*. Towards Data Science.

**[9]** Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). *Rethinking the
Inception Architecture for Computer Vision*. IEEE Conference on Computer Vision and Pattern
Recognition, pp. 2818–2826. arXiv:1512.00567.

**[10]** Dowson, D. C., Landau, B. V. (1982). *The Fréchet distance between multivariate
normal distributions*. Journal of Multivariate Analysis, 12(3), pp. 450–455.

**[11]** Kingma, D. P., Ba, J. (2015). *Adam: A Method for Stochastic Optimization*.
International Conference on Learning Representations. arXiv:1412.6980.

**[12]** Ioffe, S., Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network
Training by Reducing Internal Covariate Shift*. International Conference on Machine
Learning, pp. 448–456. arXiv:1502.03167.

**[13]** Maas, A. L., Hannun, A. Y., Ng, A. Y. (2013). *Rectifier Nonlinearities Improve
Neural Network Acoustic Models*. ICML Workshop on Deep Learning for Audio, Speech and
Language Processing.

**[14]** Chollet, F. et al. (2015). *Keras*. https://keras.io

**[15]** Abadi, M. et al. (2016). *TensorFlow: A System for Large-Scale Machine Learning*.
12th USENIX Symposium on Operating Systems Design and Implementation, pp. 265–283.

**[16]** Odena, A., Olah, C., Shlens, J. (2017). *Conditional Image Synthesis with Auxiliary
Classifier GANs*. International Conference on Machine Learning, PMLR 70, pp. 2642–2651.
arXiv:1610.09585.

**[17]** Arjovsky, M., Bottou, L. (2017). *Towards Principled Methods for Training
Generative Adversarial Networks*. International Conference on Learning Representations.
arXiv:1701.04862.

**[18]** Metz, L., Poole, B., Pfau, D., Sohl-Dickstein, J. (2017). *Unrolled Generative
Adversarial Networks*. International Conference on Learning Representations.
arXiv:1611.02163.

**[19]** Lucic, M., Kurach, K., Michalski, M., Gelly, S., Bousquet, O. (2018). *Are GANs
Created Equal? A Large-Scale Study*. Advances in Neural Information Processing Systems 31.
arXiv:1711.10337.
