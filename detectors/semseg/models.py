"""
Semantic segmentation models (semseg task), all trained from scratch under the common protocol.

DeepLabv3-ResNet50  Chen, Papandreou, Schroff & Adam, arXiv 1706.05587; torchvision segmentation.deeplabv3_resnet50
                    (output stride 8, ASPP rates 12/24/36, aux FCNHead weight 0.5).

[Unified] no ImageNet weights (the papers all start from ImageNet), common init, no mean / std, 608 input with the
YOLO-paper augmentation, Adam 1e-4 constant, cross-entropy with ignore 255 on the logits upsampled to the input,
PreciseBN for BN models (micro batch 2), K = C + 1 classes.
"""


from torchvision.models.segmentation import deeplabv3_resnet50

from detectors.semseg.common import SemSegBase


class _PreciseBN:
    precise_bn, precise_bn_images, precise_bn_batch_size = True, 1600, 16


class TorchvisionSeg(_PreciseBN, SemSegBase):
    aux_weight = 0.5

    def __init__(self, num_classes, ctor):
        super().__init__(num_classes)
        self.net = ctor(weights=None, weights_backbone=None, num_classes=self.K, aux_loss=True)

    def logits(self, x):
        out = self.net(x)
        return out["out"], out.get("aux") if self.training else None


class DeepLabV3(TorchvisionSeg):
    def __init__(self, num_classes):
        super().__init__(num_classes, deeplabv3_resnet50)


# ---------------------------------------------------------------- SegFormer (NVlabs mix_transformer.py)


MODELS = {"deeplabv3": DeepLabV3}   # [Release] this repository's model only


def make_build(name):
    def build_model(task, num_classes):
        return MODELS[name](num_classes)
    return build_model
