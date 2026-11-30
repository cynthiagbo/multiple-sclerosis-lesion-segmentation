import os
import shutil
import tempfile
import numpy as np
import nibabel as nib
import traceback
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Resized, EnsureTyped, Orientationd, ConcatItemsd
from monai.inferers import sliding_window_inference
from preprocessing import co_registration, resample, bias_field_correction, normalize
from models import get_swinunetr_model
from scipy.ndimage import zoom
from nilearn import plotting

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_swinunetr_model()
model.load_state_dict(torch.load("C:/TFG/model/swinunetr_augmentations_prob01.pth", map_location=device))
model.to(device)
model.eval()

SEGMENTATION_DIR = "segmentaciones"
os.makedirs(SEGMENTATION_DIR, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
        <head>
            <title>Segmentación</title>
            <link href="https://fonts.googleapis.com/css2?family=Reddit+Sans+Condensed:wght@500&display=swap" rel="stylesheet">
            <style>
                html, body {
                    font-family: 'Reddit Sans Condensed', sans-serif;
                    font-size: 18px;
                    background-color: #f4f6f8;
                    margin: 0;
                    padding: 0;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    align-items: center;
                    height: auto;
                    min-height: 100vh;
                    overflow-y: auto;
                }
                h1 {
                    color: #333;
                    margin-bottom: 15px;
                    font-weight: bold;
                    padding: 20px;
                    text-align: center;
                    border: 2px solid #007BFF;
                    border-radius: 10px;
                    background-color: #ecf0f1;
                    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
                }
                p.description {
                    color: #555;
                    max-width: 600px;
                    margin-bottom: 20px;
                    font-size: 16x;
                    text-align: center;
                }
                form {
                    background-color: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
                    width: 100%;
                    max-width: 400px;
                    font-family: 'Reddit Sans Condensed', sans-serif;
                }
                label {
                    display: block;
                    margin-top: 15px;
                    color: #555;
                    font-weight: bold;
                    font-family: 'Reddit Sans Condensed', sans-serif;
                    font-size: 16x;
                }
                input[type="file"] {
                    margin-top: 5px;
                    width: 100%;
                    font-family: 'Reddit Sans Condensed', sans-serif;
                }
                input[type="submit"] {
                    margin-top: 25px;
                    padding: 10px;
                    width: 100%;
                    background-color: #007BFF;
                    border: none;
                    color: white;
                    font-size: 16px;
                    border-radius: 5px;
                    cursor: pointer;
                    transition: background-color 0.3s;
                    font-family: 'Reddit Sans Condensed', sans-serif;
                }
                input[type="submit"]:hover {
                    background-color: #0056b3;
                }

                .reset-btn {
                    margin-top: 10px;
                    padding: 10px;
                    width: 160px;
                    background-color: #007BFF;
                    color: white;
                    border: none;
                    border-radius: 5px;
                    font-size: 16px;
                    cursor: pointer;
                    transition: background-color 0.3s;
                    font-family: 'Reddit Sans Condensed', sans-serif;
                }

                .reset-btn:hover {
                    background-color: #0056b3;
                }

                #spinner {
                    display: block;           /* para que responda a margin: auto */
                    margin: 10px auto;        /* 10px arriba/abajo, auto a los lados */
                    border: 6px solid #f3f3f3;
                    border-top: 6px solid #007BFF;
                    border-radius: 50%;
                    width: 40px;
                    height: 40px;
                    animation: spin 1s linear infinite;
                }
                @keyframes spin {
                    0% { transform: rotate(0deg); }
                    100% { transform: rotate(360deg); }
                }

                #viewer {
                    width: 60vw;
                    height: auto;    
                    display: block;
                    margin: 20px auto;
                }
            </style>
        </head>
        <body>
            <h1>Segmentación de Imágenes de Esclerosis Múltiple</h1>
            <p id="description" class="description">
                Esta aplicación permite segmentar automáticamente lesiones de esclerosis múltiple a partir de resonancias magnéticas. 
                Sube las imágenes en formato <strong>.nii.gz</strong> para las secuencias T1, T2 y FLAIR, y pulsa <strong>Segmentar</strong>. 
            </p>

            <form id="upload-form" enctype="multipart/form-data">
                <label for="t1_file">T1:</label>
                <input type="file" name="t1_file" accept=".nii.gz" required>

                <label for="t2_file">T2:</label>
                <input type="file" name="t2_file" accept=".nii.gz" required>

                <label for="flair_file">FLAIR:</label>
                <input type="file" name="flair_file" accept=".nii.gz" required>

                <input type="submit" value="Segmentar" id="submit-button">
            </form>

            <div id="status-text" style="margin-top: 20px; font-weight: bold; color: #007BFF; display: none;">
                Segmentando...
            </div>

            <div id="spinner" class="spinner" style="display: none; margin-top: 10px;"></div>

            <img id="viewer" src="{{ viewer_url }}" style="display: none">
            
            <button id="reset-button" class="reset-btn" style="display:none;">Empezar de nuevo</button>

            <script>
                const description = document.getElementById("description");
                const form = document.getElementById("upload-form");
                const statusText = document.getElementById("status-text");
                const spinner = document.getElementById("spinner");
                const submitButton = document.getElementById("submit-button");
                const viewer = document.getElementById("viewer");
                const resetButton = document.getElementById("reset-button");

                form.addEventListener("submit", function(event) {
                    event.preventDefault();

                    const formData = new FormData(form);

                    const t1File = formData.get("t1_file");
                    const t2File = formData.get("t2_file");
                    const flairFile = formData.get("flair_file");

                    const isT1Valid = t1File && t1File.name.toLowerCase().includes("t1") && t1File.name.endsWith(".nii.gz");
                    const isT2Valid = t2File && t2File.name.toLowerCase().includes("t2") && t2File.name.endsWith(".nii.gz");
                    const isFlairValid = flairFile && flairFile.name.toLowerCase().includes("flair") && flairFile.name.endsWith(".nii.gz");

                    if (!isT1Valid || !isT2Valid || !isFlairValid) {
                        spinner.style.display = "none";
                        statusText.style.display = "block";
                        statusText.style.color = "red";
                        statusText.textContent = "Asegúrese de subir el archivo correcto para cada modalidad T1, T2 y FLAIR";
                        submitButton.disabled = false;
                        submitButton.value = "Segmentar";
                        return;
                    }

                    const xhr = new XMLHttpRequest();

                    submitButton.disabled = true;
                    submitButton.value = "Segmentando...";
                    statusText.style.display = "none";

                    spinner.style.display = "block";

                    xhr.open("POST", "/segment/", true);
                
                    xhr.onload = function() {
                        submitButton.disabled = false;
                        submitButton.value = "Segmentar";
                        spinner.style.display = "none";

                        if (xhr.status === 200) {
                            statusText.style.display = "none";
                            const response = JSON.parse(xhr.responseText);
                            
                            if (response.viewer_url) {
                                description.style.display = "none";
                                viewer.src = response.viewer_url;
                                viewer.style.display = "block";
                                form.style.display = "none";
                                resetButton.style.display = "inline-block";
                            }

                        } else {
                            statusText.style.display = "block";
                            statusText.style.color = "red";
                            statusText.textContent = "Error al segmentar. Intenta de nuevo.";
                        }
                    };

                    xhr.onerror = function() {
                        submitButton.disabled = false;
                        submitButton.value = "Segmentar";
                        spinner.style.display = "none";
                        statusText.style.color = "red";
                        statusText.textContent = "Error de conexión";
                    };

                    xhr.send(formData);
                });

                resetButton.addEventListener("click", () => {
                    viewer.src = "";
                    viewer.style.display = "none";
                    resetButton.style.display = "none";
                    
                    form.style.display = "block";
                    form.reset();

                    submitButton.disabled = false;
                    submitButton.value = "Segmentar";

                    statusText.style.display = "none";
                    statusText.textContent = "";

                    description.style.display = "block";
                });
            </script>
        </body>
    </html>
    """

@app.post("/segment/")
async def segment_images(
    t1_file: UploadFile = File(...),
    t2_file: UploadFile = File(...),
    flair_file: UploadFile = File(...)
):

    for f in [t1_file, t2_file, flair_file]:
        if not f.filename.endswith(".nii.gz"):
            raise HTTPException(status_code=400, detail="Solo se permiten archivos .nii.gz")

    tmp_dir = tempfile.mkdtemp()

    try:
        #Guardar archivos subidos
        t1_path = os.path.join(tmp_dir, "T1.nii.gz")
        t2_path = os.path.join(tmp_dir, "T2.nii.gz")
        flair_path = os.path.join(tmp_dir, "FLAIR.nii.gz")

        async def save_file(upload_file, path):
            with open(path, "wb") as buffer:
                buffer.write(await upload_file.read())

        await save_file(t1_file, t1_path)
        await save_file(t2_file, t2_path)
        await save_file(flair_file, flair_path)
        
        #Cargar cada imagen
        t1_img = nib.load(t1_path)
        t1_data = t1_img.get_fdata()
        t1_affine = t1_img.affine
        t1_spacing = t1_img.header.get_zooms()

        t2_img = nib.load(t2_path)
        t2_data = t2_img.get_fdata()

        flair_img = nib.load(flair_path)
        flair_data = flair_img.get_fdata()

        #Registrar T2 y FLAIR a la T1 proporcionada por el usuario
        t2_reg = co_registration(t1_data, t2_data)
        flair_reg = co_registration(t1_data, flair_data)

        t2_reg_path = os.path.join(tmp_dir, "T2_registered.nii.gz")
        flair_reg_path = os.path.join(tmp_dir, "FLAIR_registered.nii.gz")

        nib.save(nib.Nifti1Image(t2_reg, t1_affine), t2_reg_path)
        nib.save(nib.Nifti1Image(flair_reg, t1_affine), flair_reg_path)

        t2_reg_img = nib.load(t2_reg_path)
        flair_reg_img = nib.load(flair_reg_path)

        #Resample
        t1_resampled_path = os.path.join(tmp_dir, "T1_resampled.nii.gz")
        t2_resampled_path = os.path.join(tmp_dir, "T2_resampled.nii.gz")
        flair_resampled_path = os.path.join(tmp_dir, "FLAIR_resampled.nii.gz")

        new_spacing = (1, 1, 1)
        t1_resampled = resample(t1_data, t1_img.affine, t1_spacing, new_spacing)
        t2_resampled = resample(t2_reg_img.get_fdata(), t1_img.affine, t1_spacing, new_spacing)
        flair_resampled = resample(flair_reg_img.get_fdata(), t1_img.affine, t1_spacing, new_spacing)

        nib.save(nib.Nifti1Image(t1_resampled, t1_img.affine), t1_resampled_path)
        nib.save(nib.Nifti1Image(t2_resampled, t1_img.affine), t2_resampled_path)
        nib.save(nib.Nifti1Image(flair_resampled, t1_img.affine), flair_resampled_path)

        #Bias field correction
        t1_bias_path = os.path.join(tmp_dir, "T1_biascorr.nii.gz")
        t2_bias_path = os.path.join(tmp_dir, "T2_biascorr.nii.gz")
        flair_bias_path = os.path.join(tmp_dir, "FLAIR_biascorr.nii.gz")

        bias_field_correction(t1_resampled_path, t1_bias_path)
        bias_field_correction(t2_resampled_path, t2_bias_path)
        bias_field_correction(flair_resampled_path, flair_bias_path)

        #Normalización
        t1_img_norm = nib.load(t1_bias_path)
        t2_img_norm = nib.load(t2_bias_path)
        flair_img_norm = nib.load(flair_bias_path)

        t1_norm_arr = normalize(t1_img_norm.get_fdata())
        t2_norm_arr = normalize(t2_img_norm.get_fdata())
        flair_norm_arr = normalize(flair_img_norm.get_fdata())

        t1_norm_path = os.path.join(tmp_dir, "T1_normalized.nii.gz")
        t2_norm_path = os.path.join(tmp_dir, "T2_normalized.nii.gz")
        flair_norm_path = os.path.join(tmp_dir, "FLAIR_normalized.nii.gz")

        nib.save(nib.Nifti1Image(t1_norm_arr, t1_affine), t1_norm_path)
        nib.save(nib.Nifti1Image(t2_norm_arr, t1_affine), t2_norm_path)
        nib.save(nib.Nifti1Image(flair_norm_arr, t1_affine), flair_norm_path)

        transform = Compose([
            LoadImaged(keys=["t1", "t2", "flair"]),
            EnsureChannelFirstd(keys=["t1", "t2", "flair"]),
            Orientationd(keys=["t1", "t2", "flair"], axcodes="RAS"),
            Resized(keys=["t1", "t2", "flair"], spatial_size=(96, 96, 96), mode="trilinear"),
            ConcatItemsd(keys=["t1", "t2", "flair"], name="image"),
            EnsureTyped(keys=["image"])
        ])

        data = transform({
            "t1": t1_norm_path,
            "t2": t2_norm_path,
            "flair": flair_norm_path
        })

        input_tensor = data["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            output = sliding_window_inference(input_tensor, (96, 96, 96), 1, model)

        output_seg = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

        output_seg = output_seg.astype(np.uint8)

        t1_norm_img = nib.load(t1_norm_path)

        #Cargar T1 preprocesada y voltear eje x
        t1_preproc_img = nib.load(t1_norm_path)
        t1_preproc_arr = t1_preproc_img.get_fdata()
        #Flip de izquierda a derecha
        t1_preproc_arr_flipped = np.flip(t1_preproc_arr, axis=0)

        t1_norm_img = nib.Nifti1Image(t1_preproc_arr_flipped, t1_preproc_img.affine)

        zoom_factors = (
            t1_norm_arr.shape[0] / output_seg.shape[0],
            t1_norm_arr.shape[1] / output_seg.shape[1],
            t1_norm_arr.shape[2] / output_seg.shape[2],
        )
        output_seg_resized = zoom(output_seg, zoom=zoom_factors, order=0).astype(np.uint8)

        #Segmentación redimensionada
        seg_resized_img = nib.Nifti1Image(output_seg_resized, t1_norm_img.affine)

        #Mostrar la segmentación sobre T1
        view = plotting.plot_roi(
            roi_img=seg_resized_img,
            bg_img=t1_norm_img
        )

        n_files = len([f for f in os.listdir(SEGMENTATION_DIR) if f.endswith('.png')])
        filename = f"segmentation_{n_files + 1}.png"
        save_path = os.path.join(SEGMENTATION_DIR, filename)

        view.savefig(save_path)

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": f"Error procesando imágenes: {str(e)}"})

    finally:
        shutil.rmtree(tmp_dir)

    return {"message": "Segmentación completada",
            "viewer_url": f"/visualization/{filename}"}


@app.get("/visualization/{filename}")
async def get_visualization(filename: str):
    file_path = os.path.join(SEGMENTATION_DIR, filename)
    if os.path.exists(file_path):
        return FileResponse(path=file_path, media_type="image/png")
    else:
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
