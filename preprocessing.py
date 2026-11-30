from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Orientationd, \
    ConcatItemsd, RandFlipd, RandScaleIntensityd, RandShiftIntensityd, \
    Resized, EnsureTyped

def get_train_transforms():
    return Compose([
        LoadImaged(keys=["image", "label"]), #image es lista [t1, t2, flair]
        EnsureChannelFirstd(keys=["image", "label"]),
        EnsureTyped(keys=["image", "label"]), #Garantiza que imagen y label sean tensores
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        Resized(keys=["label"], spatial_size=(96, 96, 96), mode="nearest"),
        ConcatItemsd(keys=["image"], name="image"),
        #Augmentations
        #Alteran la geometria espacial para evitar sobreajuste
        RandFlipd(keys=["image", "label"], prob=0.1, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.1, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.1, spatial_axis=2),

        #Cambios en la intensidad para simular variabilidad del escaner
        RandScaleIntensityd(keys=["image"], prob=0.1, factors=0.1),
        RandShiftIntensityd(keys=["image"], prob=0.1, offsets=0.1),
    ])

def get_val_transforms():
    return Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        EnsureTyped(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        Resized(keys=["label"], spatial_size=(96, 96, 96), mode="nearest"),
        ConcatItemsd(keys=["image"], name="image")
    ])


import nibabel as nib 
import SimpleITK as sitk
import nibabel.processing as nibproc
from dipy.align.reslice import reslice
import os
import traceback

def co_registration(fixed_image, moving_image):
    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
    registration_method.SetInterpolator(sitk.sitkLinear)

    final_transform = registration_method.Execute(sitk.GetImageFromArray(fixed_image),
                                                  sitk.GetImageFromArray(moving_image))
    return sitk.GetArrayFromImage(sitk.Resample(sitk.GetImageFromArray(moving_image),
                                                sitk.GetImageFromArray(fixed_image),
                                                final_transform, sitk.sitkLinear, 0.0,
                                                sitk.sitkFloat32))

def co_registration_mask(fixed_image, moving_image):
    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
    registration_method.SetInterpolator(sitk.sitkNearestNeighbor)

    final_transform = registration_method.Execute(sitk.GetImageFromArray(fixed_image),
                                                  sitk.GetImageFromArray(moving_image))
    return sitk.GetArrayFromImage(sitk.Resample(sitk.GetImageFromArray(moving_image),
                                                sitk.GetImageFromArray(fixed_image),
                                                final_transform, sitk.sitkNearestNeighbor, 0.0,
                                                sitk.sitkUInt8)) 

def resample(image, affine, original_spacing, new_spacing=(1.0, 1.0, 1.0)):
    resampled_image, _ = reslice(image, affine, original_spacing, new_spacing, order=1)
    return resampled_image

def resample_mask(image, affine, original_spacing, new_spacing=(1.0, 1.0, 1.0)):
    resampled_mask, _ = reslice(image, affine, original_spacing, new_spacing, order=0)
    return resampled_mask

def bias_field_correction(input_path, output_path):
    img = sitk.ReadImage(input_path)
    mask_img = sitk.OtsuThreshold(img, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrected_img = corrector.Execute(img, mask_img)
    sitk.WriteImage(corrected_img, output_path)

def normalize(image):
    return (image - image.min()) / (image.max() - image.min())

def normalize_and_save(input_path, output_dir, output_name):
    img = nib.load(input_path)
    arr = normalize(img.get_fdata())
    nib.save(nib.Nifti1Image(arr, img.affine), os.path.join(output_dir, output_name))


#Preprocesamiento por paciente
def preprocess_timepoint(time_dir, output_dir):
    files = os.listdir(time_dir)
    t1_file = next(f for f in files if '_T1.nii.gz' in f)
    t2_file = next(f for f in files if '_T2.nii.gz' in f)
    flair_file = next(f for f in files if '_FLAIR.nii.gz' in f)
    mask_file = next(f for f in files if '_MASK.nii.gz' in f)

    if not mask_file:
        return

    os.makedirs(output_dir, exist_ok=True)


    t1_path = os.path.join(time_dir, t1_file)
    t2_path = os.path.join(time_dir, t2_file)
    flair_path = os.path.join(time_dir, flair_file)
    mask_path = os.path.join(time_dir, mask_file)

    t1_img = nib.load(t1_path)
    t1_data = t1_img.get_fdata()
    t1_spacing = t1_img.header.get_zooms()

    t2_img = nib.load(t2_path)
    t2_data = t2_img.get_fdata()

    flair_img = nib.load(flair_path)
    flair_data = flair_img.get_fdata()

    mask_img = nib.load(mask_path)
    mask_data = mask_img.get_fdata()

    #Registro de T2 y FLAIR a T1
    t2_registered = co_registration(t1_data, t2_data)
    flair_registered = co_registration(t1_data, flair_data)
    mask_registered = co_registration_mask(t1_data, mask_data)

    reg_t2_path = os.path.join(output_dir, "t2_reg.nii.gz")
    reg_flair_path = os.path.join(output_dir, "flair_reg.nii.gz")
    reg_mask_path = os.path.join(output_dir, "mask_reg.nii.gz")
    
    nib.save(nib.Nifti1Image(t2_registered, t1_img.affine), reg_t2_path)
    nib.save(nib.Nifti1Image(flair_registered, t1_img.affine), reg_flair_path)
    nib.save(nib.Nifti1Image(mask_registered, t1_img.affine), reg_mask_path)
    
    #Cargar registrados y obtener spacing real
    t2_reg_img = nib.load(reg_t2_path)
    flair_reg_img = nib.load(reg_flair_path)
    mask_reg_img = nib.load(reg_mask_path)

    #Resample
    t1_resampled_path = os.path.join(output_dir, "t1_resampled.nii.gz")
    t2_resampled_path= os.path.join(output_dir, "t2_resampled.nii.gz")
    flair_resampled_path = os.path.join(output_dir, "flair_resampled.nii.gz")
    mask_resampled_path = os.path.join(output_dir, "mask_resampled.nii.gz")

    new_spacing = (1, 1, 1)
    t1_resampled = resample(t1_data, t1_img.affine, t1_spacing, new_spacing)
    t2_resampled = resample(t2_reg_img.get_fdata(), t1_img.affine, t1_spacing, new_spacing)
    flair_resampled = resample(flair_reg_img.get_fdata(), t1_img.affine, t1_spacing, new_spacing)
    mask_resampled = resample_mask(mask_reg_img.get_fdata(), t1_img.affine, t1_spacing, new_spacing)

    nib.save(nib.Nifti1Image(t1_resampled, t1_img.affine), t1_resampled_path)
    nib.save(nib.Nifti1Image(t2_resampled, t1_img.affine), t2_resampled_path)
    nib.save(nib.Nifti1Image(flair_resampled, t1_img.affine), flair_resampled_path)
    nib.save(nib.Nifti1Image(mask_resampled, t1_img.affine), mask_resampled_path)

    #Bias field correction
    t1_bias = os.path.join(output_dir, "t1_biascorr.nii.gz")
    t2_bias = os.path.join(output_dir, "t2_biascorr.nii.gz")
    flair_bias = os.path.join(output_dir, "flair_biascorr.nii.gz")

    bias_field_correction(t1_resampled_path, t1_bias)
    bias_field_correction(t2_resampled_path, t2_bias)
    bias_field_correction(flair_resampled_path, flair_bias)

    #Normalización
    normalize_and_save(t1_bias, output_dir, "t1_final.nii.gz")
    normalize_and_save(t2_bias, output_dir, "t2_final.nii.gz")
    normalize_and_save(flair_bias, output_dir, "flair_final.nii.gz")

    
#preprocesar todos los pacientes
def preprocess_all(root_dir="C:/TFG/imagenes", output_dir="C:/TFG/preprocesado"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for paciente in os.listdir(root_dir):
        paciente_dir = os.path.join(root_dir, paciente)
        if not os.path.isdir(paciente_dir):
            continue

        for timepoint in os.listdir(paciente_dir):
            time_dir = os.path.join(paciente_dir, timepoint)
            out_dir = os.path.join(output_dir, paciente, timepoint)

            try:
                print(f"Procesando: {paciente} - {timepoint}")
                preprocess_timepoint(time_dir, out_dir)
                print(f"Completado: {paciente} - {timepoint}\n")
            except Exception as e:
                print(f"Error procesando {paciente} - {timepoint}")
                traceback.print_exc()
                continue