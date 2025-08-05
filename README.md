# Supervised Learning and SCST Image Captioning on Flickr30k: 

## Overview

This repository contains the code and resources for an image captioning project that explores the impact of Reinforcement Learning (RL), specifically Self-Critical Sequence Training (SCST), on improving the semantic performance of image captioning models. The project implements and analyzes a system that combines Supervised Learning (SL) and SCST to generate natural language descriptions for images. The experiments are conducted on the Flickr30k dataset, and the results highlight the trade-offs between n-gram consensus and semantic fidelity when optimizing for specific evaluation metrics [1].

## Key Features

*   **Implementation of Supervised Learning (SL):** Training an encoder-decoder model with cross-entropy loss to establish a baseline for image captioning [1].
*   **Integration of Self-Critical Sequence Training (SCST):** Fine-tuning the SL-trained model using RL to directly optimize the CIDEr metric [1].
*   **Analysis of Metric-Driven Trade-offs:** Investigating the impact of SCST on various evaluation metrics, including BLEU, METEOR, CIDEr, and SPICE [1].
*   **Detailed Evaluation:** Providing quantitative and qualitative analysis of the generated captions to understand the practical differences between SL and SCST models [1].
*   **Flickr30k Dataset:** Utilizing the Flickr30k dataset, containing 31,783 images, each with five human-generated captions [1].
*   **ResNet-101 Encoder and LSTM Decoder:** Employing a ResNet-101 [6] for image encoding and an LSTM [7] with attention for caption decoding.
*   **Code and Training Details:** Notebook provides detailed steps for preprocessing, model building, training, and evaluation [2].


## Setup Instructions

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/ManojG9891/Supervised-Learning-and-SCST-Image-Captioning-on-Flickr30k.git
    cd Supervised-Learning-and-SCST-Image-Captioning-on-Flickr30k
    ```

2.  **Install the required dependencies:**

    ```bash
    pip install numpy pandas matplotlib requests nltk torch torchvision scikit-learn tqdm  pycocoevalcap
    ```


## Usage

1.  **Open the `image-captioning-SL vs RL.ipynb` in Jupyter Notebook or Colab:**

2.  **Execute the image_captioning.ipynb notebook:**
Open the notebook and run each cell in order. The notebook is designed to automatically download the Flickr30k dataset and GloVe embeddings to the designated directories, and guide you through preprocessing, training, and evaluation. Follow the comments within the notebook for details on each step.

## Code Overview

The core components of the project are implemented in the Jupyter Notebook:

*   **Data Loading and Preprocessing:** Utilizes `torchvision.transforms` [2] for image preprocessing and custom tokenization for text data.
*   **Model Architecture:** Defines the ResNet-101 encoder and LSTM decoder with additive attention mechanism [1].
*   **Training Procedures:** Implements supervised learning and reinforcement learning training loops with detailed logging and checkpointing [2].
*   **Evaluation Metrics:** Calculates BLEU, METEOR, CIDEr, and SPICE scores to evaluate the generated captions [2].

## Results

The project demonstrates that fine-tuning an image captioning model with SCST can improve n-gram based metrics (e.g., BLEU scores) but may also lead to a degradation in semantic fidelity (SPICE score) [1]. The results highlight the importance of using diverse evaluation metrics to assess the overall quality of image captioning models.

| Metric  | SL Score | RL Score | Improvement |
| :------- | :------- | :------- | :---------- |
| BLEU-1  | 0.634    | 0.678    | +7.0%       |
| BLEU-2  | 0.422    | 0.451    | +7.0%       |
| BLEU-3  | 0.284    | 0.305    | +7.3%       |
| BLEU-4  | 0.190    | 0.202    | +6.4%       |
| METEOR  | 0.385    | 0.387    | +0.6%       |
| CIDEr   | 0.336    | 0.341    | +1.4%       |
| SPICE   | 0.113    | 0.108    | -4.6%       |



## Acknowledgements

*   This project was conducted by Ramya B N, Manoj G, Kushal N S, Chandra N, and Eshwar Siddartha T [1].
*   The implementation builds upon existing research in image captioning and reinforcement learning [2, 13].

## References

1.  Ramya B N, Manoj G, Kushal N S, Chandra N, Eshwar Siddartha T. Supervised Learning and SCST Image Captioning on Flickr30k: Analyzing Metric-Driven Trade-offs in Semantic Performance. International Journal of Research Publication and Reviews, Vol 6, Issue 4, pp 15750-15761 April 2025.
2.  Vinyals, O., Toshev, A., Bengio, S., & Erhan, D. (2015). Show and Tell: A Neural Image Caption Generator. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 3156-3164).
3.  Anderson, P., Fernando, B., Johnson, M., & Gould, S. (2016). SPICE: Semantic Propositional Image Caption Evaluation. In European Conference on Computer Vision (ECCV).
4.  Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural Machine Translation by Jointly Learning to Align and Translate. arXiv preprint arXiv:1409.0473.
5.  He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 770-778).
6.  Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
7.  Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. In Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP) (pp. 1532-1543).
8.  Young, P., Lai, A., Hodosh, M., & Hockenmaier, J. (2014). From Image Descriptions to Visual Denotations: New Similarity Metrics for Semantic Inference over Event Descriptions. In Proceedings of the 52nd Annual Meeting of the Association for Computational Linguistics (ACL) (pp. 616-625).
9. Rennie, S. J., Marcheret, E., Mroueh, Y., Ross, J., & Goel, V. (2017). Self-critical Sequence Training for Image Captioning. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (pp. 7008-7024).
10. Flickr30k Dataset:
    *   To view :
    [https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset).
    *   To Download :
    [https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part00](https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part00)  ,  [https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part01](https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part01)  ,  [https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part02](https://github.com/awsaf49/flickr-dataset/releases/download/v1.0/flickr30k_part02)


