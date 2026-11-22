"""Pathology foundation models -> registers.
load_fm(name, device) returns (registers, dim, n_registers, (mean, std)), where registers(x) maps a batch of
normalised 224 x 224 tiles (B, 3, 224, 224) to the register tokens (B, R, D)."""
import torch

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
GENBIO = ((0.697, 0.575, 0.728), (0.188, 0.240, 0.187))
HOPT = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
HIBOU = ((0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816))


def _regs(out, R, n_patch=256):                    # token layout [cls, r_0..r_{R-1}, patches]
    assert out.shape[1] == 1 + R + n_patch, (out.shape, R, n_patch)
    return out[:, 1:1 + R]


def load_uni2h(device):
    import timm
    m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224,
                          patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                          embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                          no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                          act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True).eval().to(device)
    return (lambda x: _regs(m.forward_features(x), 8)), 1536, 8, IMAGENET


def load_virchow2(device):
    import timm
    m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                          mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU).eval().to(device)
    return (lambda x: _regs(m(x), 4)), 1280, 4, IMAGENET


def load_hoptimus0(device):
    import timm
    m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                          dynamic_img_size=False).eval().to(device)
    return (lambda x: _regs(m.forward_features(x), 4)), 1536, 4, HOPT


def load_hibou_l(device):
    from transformers import AutoModel
    m = AutoModel.from_pretrained("histai/hibou-L", trust_remote_code=True).eval().to(device)
    return (lambda x: _regs(m(pixel_values=x).last_hidden_state, 4)), 1024, 4, HIBOU


def load_genbio(device):
    from transformers import AutoModel
    m = AutoModel.from_pretrained("genbio-ai/genbio-pathfm", trust_remote_code=True).eval().to(device)
    d, R = m.backbone.embed_dim, m.backbone.n_storage_tokens

    def registers(x):                              # one pass per colour channel, concatenated
        b, _, h, w = x.shape
        out = m.backbone.forward_features(x.reshape(b * 3, 1, h, w))
        return out["x_storage_tokens"].view(b, 3, R, d).permute(0, 2, 1, 3).reshape(b, R, 3 * d)

    return registers, 3 * d, R, GENBIO


FMS = {"uni2h": load_uni2h, "virchow2": load_virchow2, "hoptimus0": load_hoptimus0,
       "hibou_l": load_hibou_l, "genbio": load_genbio}


def load_fm(name, device="cuda"):
    return FMS[name](device)
