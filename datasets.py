import rasterio
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import warnings

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

class CBERS4MUXDataset(Dataset):
    """
    Dataset para imagens CBERS-4 MUX.
    - Carrega as 4 bandas originais (B, G, R, NIR) com rasterio.
    - Opcionalmente, calcula e adiciona índices espectrais como canais extras.
    """
    def __init__(self, red_image_paths, green_image_paths, blue_image_paths, nir_image_paths, mask_paths,
                 indices_to_add=None, transform=None):
        """
        Args:
            ... (caminhos para as imagens e máscaras)
            indices_to_add (list, optional): Lista de strings com os nomes dos índices a serem adicionados
                                            como canais. Ex: ['NDVI', 'EVI']. Default é None.
            transform (callable, optional): Transformações/augmentations a serem aplicadas.
        """
        self.red_image_paths = red_image_paths
        self.green_image_paths = green_image_paths
        self.blue_image_paths = blue_image_paths
        self.nir_image_paths = nir_image_paths
        self.mask_paths = mask_paths
        self.indices_to_add = indices_to_add if indices_to_add is not None else []
        self.transform = transform

    def __len__(self):
        return len(self.red_image_paths)

    def __getitem__(self, idx):
        # --- 1. CARREGAMENTO DAS BANDAS COM RASTERIO ---
        # Carrega as bandas e já converte para float32 para os cálculos
        with rasterio.open(self.red_image_paths[idx]) as src:
            image_red = src.read(1).astype(np.float32)
        with rasterio.open(self.green_image_paths[idx]) as src:
            image_green = src.read(1).astype(np.float32)
        with rasterio.open(self.blue_image_paths[idx]) as src:
            image_blue = src.read(1).astype(np.float32)
        with rasterio.open(self.nir_image_paths[idx]) as src:
            image_nir = src.read(1).astype(np.float32)

        all_bands = [image_blue, image_green, image_red, image_nir]

        if self.indices_to_add:
            np.seterr(divide='ignore', invalid='ignore')

            if 'NDVI' in self.indices_to_add:
                ndvi = (image_nir - image_red) / (image_nir + image_red)
                all_bands.append(np.nan_to_num(ndvi))

            if 'NDWI' in self.indices_to_add:
                ndwi_green = (image_green - image_nir) / (image_green + image_nir)
                all_bands.append(np.nan_to_num(ndwi_green))

            if 'GNDVI' in self.indices_to_add:
                gndvi = (image_nir - image_green) / (image_nir + image_green)
                all_bands.append(np.nan_to_num(gndvi))

        combined_image = np.stack(all_bands, axis=-1)
        combined_image[:, :, :4] = combined_image[:, :, :4] / 4095.0

        mask_rgba = Image.open(self.mask_paths[idx]).convert("RGBA")
        _, _, _, alpha = mask_rgba.split()
        mask = np.array(alpha)
        mask = (mask > 128).astype(np.float32)

        if self.transform:
            transformed = self.transform(image=combined_image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        return image, mask.unsqueeze(0)

class CBERS4MUXDatasetWHidrographyOverlay(Dataset):
    def __init__(self, red_image_paths, green_image_paths, blue_image_paths, nir_image_paths, mask_paths, hidrography_paths,
                 indices_to_add=None, transform=None, overlay_alpha=0.5):
        self.red_image_paths = red_image_paths
        self.green_image_paths = green_image_paths
        self.blue_image_paths = blue_image_paths
        self.nir_image_paths = nir_image_paths
        self.mask_paths = mask_paths
        self.hidrography_paths = hidrography_paths
        self.indices_to_add = indices_to_add if indices_to_add is not None else []
        self.transform = transform
        self.overlay_alpha = overlay_alpha

    def __len__(self):
        return len(self.red_image_paths)
    
    def _normalize(self, band):
        """Detecta se é 8-bit ou 12-bit e normaliza para 0-1"""
        # Se o valor máximo da banda for baixo (ex: < 255), assumimos 255 como divisor seguro
        # Se for alto (ex: > 255), é raw 12-bit, usamos 4095.
        # Mas para garantir, vamos checar o tipo de dado ou forçar 255 se for TIFF exportado.
        
        # ESTRATÉGIA SEGURA:
        # Se você tem certeza que seus TIFFs são 0-255, troque 4095.0 por 255.0 abaixo.
        # Vou deixar dinâmico: se o max da imagem for > 255, divide por 4095, senão 255.
        max_val = band.max()
        if max_val > 255:
            return band / 4095.0
        else:
            return band / 255.0

    def __getitem__(self, idx):
        # --- 1. CARREGAMENTO ---
        with rasterio.open(self.red_image_paths[idx]) as src:
            image_red = src.read(1).astype(np.float32)
        with rasterio.open(self.green_image_paths[idx]) as src:
            image_green = src.read(1).astype(np.float32)
        with rasterio.open(self.blue_image_paths[idx]) as src:
            image_blue = src.read(1).astype(np.float32)
        with rasterio.open(self.nir_image_paths[idx]) as src:
            image_nir = src.read(1).astype(np.float32)

        # --- 2. TRATAMENTO DA HIDROGRAFIA (TIFF: Fundo Branco / Linha Azul) ---
        with rasterio.open(self.hidrography_paths[idx]) as src:
            # Lemos o canal R (banda 1). Fundo Branco = 255, Linha Azul = 0.
            hydro_r = src.read(1).astype(np.float32)
            
            # Normalizamos a hidrografia para 0..1 com base no maximo dela (255)
            hydro_max = 255.0 if hydro_r.max() > 1 else 1.0
            hydro_norm = hydro_r / hydro_max
            
            # MÁSCARA INVERTIDA: Onde o Red for baixo (< 0.8), é rio (azul).
            # hydro_norm será perto de 1.0 no fundo (branco) e perto de 0.0 no rio (azul)
            river_mask = (hydro_norm < 0.85).astype(np.float32)

        # --- 3. CÁLCULO DE ÍNDICES (Bruto) ---
        extra_bands = []
        if self.indices_to_add:
            np.seterr(divide='ignore', invalid='ignore')
            if 'NDVI' in self.indices_to_add:
                ndvi = (image_nir - image_red) / (image_nir + image_red)
                extra_bands.append(np.nan_to_num(ndvi))

            if 'NDWI' in self.indices_to_add:
                ndwi_green = (image_green - image_nir) / (image_green + image_nir)
                extra_bands.append(np.nan_to_num(ndwi_green))

            if 'GNDVI' in self.indices_to_add:
                gndvi = (image_nir - image_green) / (image_nir + image_green)
                extra_bands.append(np.nan_to_num(gndvi))

        # --- 4. NORMALIZAÇÃO CORRETA (0.0 a 1.0) ---
        # AQUI ESTAVA O ERRO PROVAVELMENTE
        image_red = self._normalize(image_red)
        image_green = self._normalize(image_green)
        image_blue = self._normalize(image_blue)
        image_nir = self._normalize(image_nir)

        # --- 5. BLENDING (SOBREPOSIÇÃO) ---
        # Queremos: Imagem Original + Azul Onde tem Rio
        # Fórmula: Pixel = Original * (1 - alpha*mask) + CorAzul * (alpha*mask)
        
        # alpha define a força do azul (0.6 = 60% azul, 40% imagem original embaixo)
        mask_scaled = river_mask * self.overlay_alpha

        # Aplicamos o blend apenas nos canais RGB
        # Canal AZUL: Soma intensidade
        image_blue = image_blue * (1.0 - mask_scaled) + (1.0 * mask_scaled)
        
        # Canais VERMELHO e VERDE: Reduz intensidade (para ficar azulado, não branco)
        # Onde tem rio, multiplicamos por (1 - alpha), escurecendo R e G
        image_red = image_red * (1.0 - mask_scaled)
        image_green = image_green * (1.0 - mask_scaled)

        # --- 6. EMPILHAMENTO E SAÍDA ---
        all_bands = [image_blue, image_green, image_red, image_nir] + extra_bands
        combined_image = np.stack(all_bands, axis=-1)

        mask_rgba = Image.open(self.mask_paths[idx]).convert("RGBA")
        _, _, _, alpha_ch = mask_rgba.split()
        mask = np.array(alpha_ch)
        mask = (mask > 128).astype(np.float32)

        if self.transform:
            transformed = self.transform(image=combined_image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        return image, mask.unsqueeze(0)
    
class CBERS4MUXDatasetWHidrography(Dataset):
    """
    Dataset para imagens CBERS-4 MUX.
    - Carrega as 4 bandas originais (B, G, R, NIR) com rasterio.
    - Opcionalmente, calcula e adiciona índices espectrais como canais extras.
    """
    def __init__(self, red_image_paths, green_image_paths, blue_image_paths, nir_image_paths, mask_paths, hidrography_paths,
                 indices_to_add=None, transform=None):
        """
        Args:
            ... (caminhos para as imagens e máscaras)
            indices_to_add (list, optional): Lista de strings com os nomes dos índices a serem adicionados
                                            como canais. Ex: ['NDVI', 'EVI']. Default é None.
            transform (callable, optional): Transformações/augmentations a serem aplicadas.
        """
        self.red_image_paths = red_image_paths
        self.green_image_paths = green_image_paths
        self.blue_image_paths = blue_image_paths
        self.nir_image_paths = nir_image_paths
        self.mask_paths = mask_paths
        self.hidrography_paths = hidrography_paths
        self.indices_to_add = indices_to_add if indices_to_add is not None else []
        self.transform = transform

    def __len__(self):
        return len(self.red_image_paths)

    def __getitem__(self, idx):
        # --- 1. CARREGAMENTO DAS BANDAS COM RASTERIO ---
        # Carrega as bandas e já converte para float32 para os cálculos
        with rasterio.open(self.red_image_paths[idx]) as src:
            image_red = src.read(1).astype(np.float32)
        with rasterio.open(self.green_image_paths[idx]) as src:
            image_green = src.read(1).astype(np.float32)
        with rasterio.open(self.blue_image_paths[idx]) as src:
            image_blue = src.read(1).astype(np.float32)
        with rasterio.open(self.nir_image_paths[idx]) as src:
            image_nir = src.read(1).astype(np.float32)
        with rasterio.open(self.hidrography_paths[idx]) as src:
            hidrography = src.read(1).astype(np.float32)

        all_bands = [image_blue, image_green, image_red, image_nir, hidrography]

        if self.indices_to_add:
            np.seterr(divide='ignore', invalid='ignore')

            if 'NDVI' in self.indices_to_add:
                ndvi = (image_nir - image_red) / (image_nir + image_red)
                all_bands.append(np.nan_to_num(ndvi))

            if 'NDWI' in self.indices_to_add:
                ndwi_green = (image_green - image_nir) / (image_green + image_nir)
                all_bands.append(np.nan_to_num(ndwi_green))

            if 'GNDVI' in self.indices_to_add:
                gndvi = (image_nir - image_green) / (image_nir + image_green)
                all_bands.append(np.nan_to_num(gndvi))

        combined_image = np.stack(all_bands, axis=-1)
        combined_image[:, :, :4] = combined_image[:, :, :4] / 4095.0

        mask_rgba = Image.open(self.mask_paths[idx]).convert("RGBA")
        _, _, _, alpha = mask_rgba.split()
        mask = np.array(alpha)
        mask = (mask > 128).astype(np.float32)

        if self.transform:
            transformed = self.transform(image=combined_image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        return image, mask.unsqueeze(0)