from monai.networks.nets import SwinUNETR, UNETR
from model.SegFormer3D.architectures.segformer3d import SegFormer3D
from model.EffiViTCaps.module.effiViTcaps import EffiViTCaps3D

def get_effivitcaps3d_model():
    return EffiViTCaps3D(
        in_channels=3,          
        out_channels=2,             
        val_patch_size=(96, 96, 96),
        connection="skip",
    )

def get_segformer_model():
    return SegFormer3D(
        in_channels=3,  # T1, T2, FLAIR
        embed_dims=[16, 32, 64, 128],  # dimensiones bajas para menos memoria
        num_heads=[1, 2, 4, 8],
        decoder_head_embedding_dim=128,
        num_classes=2
    )

def get_swinunetr_model():
    return SwinUNETR(
        img_size=(96, 96, 96),
        in_channels=3, #T1, T2 y FLAIR
        out_channels=2, #lesion o no lesion
        feature_size=48,
        use_checkpoint=True #ahorra memoria durante entrenamiento
    )
