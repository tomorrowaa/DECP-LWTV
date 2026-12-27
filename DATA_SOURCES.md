# DECP-LWTV benchmark data sources

The study uses eight benchmark datasets or subsets for low-light image enhancement. The links below lead to the original projects or to a collection that distributes the test images. The images remain subject to the terms set by their providers.

## Quantitative evaluation

| Dataset | Source | Data selection |
| --- | --- | --- |
| LOLv1 | [Wei et al., Deep Retinex Decomposition](https://daooshee.github.io/BMVC2018website/) | Low-light and normal-light image pairs from the original LOL release. |
| LOLv2-real | [Yang et al., LOL-v2 release](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) | Real-captured pairs in the `Real_captured` directory. |
| LOLv2-synthetic | [Yang et al., LOL-v2 release](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) | Synthetic pairs in the `Synthetic` directory of the same release. |
| SID | [Chen et al., See-in-the-Dark](https://github.com/cchen156/Learning-to-See-in-the-Dark) | Sony subset evaluated in RGB. The original release provides raw captures. |
| SICE | [Cai et al., SICE](https://github.com/csjcai/SICE) | Multi-exposure image sequences and reference images. See the Dataset section for the two parts. |

## Cross-dataset visual evaluation

| Dataset | Source | Data selection |
| --- | --- | --- |
| LSRW-Huawei | [Hai et al., R2RNet](https://github.com/JianghaiSCU/R2RNet) | Huawei subset of LSRW with paired reference images. |
| LIME | [Guo et al., LIME project](https://sites.google.com/view/xjguo/lime) · [Test images in the BIMEF collection](https://github.com/baidut/BIMEF) | Unpaired low-light images for visual comparison. |
| DICM | [Lee et al., LDR test images](https://mcl.korea.ac.kr/projects/LDR/) · [BIMEF collection](https://github.com/baidut/BIMEF) | The commercial digital camera images in the Test Images section, used for unpaired visual comparison. |
