import torch
from torch import nn

from ..hgnetv2.hgnetv2 import build_hgnetv2
from .hybrid_encoder import build_feature_encoder
from .linea_head import LINEAPostProcess as PostProcess, build_head
from .linea_utils import unproject_line_endpoints

from ..registry import MODULE_BUILD_FUNCS


class LINEA(nn.Module):
    """ This is the Cross-Attention Detector module that performs object detection """
    def __init__(self,
        backbone,
        encoder,
        decoder,
        ):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder
        
    def forward(self, samples, targets=None):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x num_classes]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, width, height). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        backbone_output = self.backbone(samples)
        features = self.encoder(backbone_output['feat_maps'])

        out = self.decoder(features, targets)
        if 'pred_line_depths' in out and 'pred_lines3d' not in out and targets is not None:
            with torch.autocast(device_type=samples.device.type, enabled=False):
                out['pred_lines3d'] = unproject_line_endpoints(
                    out['pred_lines'].float(), out['pred_line_depths'].float(), targets,
                )

        return out

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self


@MODULE_BUILD_FUNCS.registe_with_name(module_name='LINEA')
def build_linea(args):
    use_legacy_decoder = getattr(args, 'linea3d', False) and not getattr(args, 'line_depth_attention', False)
    if use_legacy_decoder and getattr(args, 'line_depth_parameterization', 'endpoints') != 'endpoints':
        raise ValueError('Alternative line_depth_parameterization settings require line_depth_attention=True.')
    if use_legacy_decoder and (getattr(args, 'slope_head', 'depth_shared') != 'depth_shared'
                               or getattr(args, 'slope_features', 'depth') != 'depth'):
        raise ValueError('Slope options require the one-shot depth head and midpoint_inverse_depth_slope.')
    if args.backbone == 'mogev2bb':
        from .mogev2_backbone import build_mogev2_backbone
        backbone = build_mogev2_backbone(args)
    else:
        backbone = build_hgnetv2(args)
    encoder = build_feature_encoder(args)
    if use_legacy_decoder:
        from .decoder_old import build_decoder
        decoder = build_decoder(args)
    else:
        decoder = build_head(args)

    model = LINEA(
        backbone,
        encoder,
        decoder,
    )

    postprocessors = PostProcess()

    return model, postprocessors
