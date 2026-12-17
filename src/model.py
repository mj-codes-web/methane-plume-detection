import segmentation_models_pytorch as smp


def build_model(in_channels=9, encoder="resnet34"):
    return smp.Unet(encoder_name=encoder, encoder_weights=None,
                    in_channels=in_channels, classes=1)
