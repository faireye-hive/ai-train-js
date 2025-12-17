 
import fs from "fs";
import sharp from "sharp";

/* =========================================
   1. UTILS (RE-USING ENCODER LOGIC)
========================================= */

// Converte Array JS (do JSON) de volta para Float32Array para o processamento
function convertToFloat32Array(pixelObject, c) {
    const arr = new Float32Array(c);
    for (let i = 0; i < c; i++) {
        // Assume que o JSON tem chaves numéricas ("0", "1", ...)
        arr[i] = pixelObject[String(i)];
    }
    return arr;
}

// Inicialização de Kernels (usamos a mesma escala do Encoder)
function randomKernels(outC, inC) {
  const kernels = [];
  for (let oc = 0; oc < outC; oc++) {
    const kernel = [];
    for (let y = 0; y < 3; y++) {
      const row = [];
      for (let x = 0; x < 3; x++) {
        const w = new Float32Array(inC);
        for (let ic = 0; ic < inC; ic++) {
          w[ic] = (Math.random() - 0.5) * 0.1; // Escala pequena para Decoder
        }
        row.push(w);
      }
      kernel.push(row);
    }
    kernels.push(kernel);
  }
  return kernels;
}

// Convolução 3x3 (A mesma do seu Encoder, que REDUZ a dimensão H/W por 2)
function conv3x3(input, kernels) {
  const h = input.length;
  const w = input[0].length;
  const inC = input[0][0].length;
  const outC = kernels.length;

  const output = [];

  for (let y = 1; y < h - 1; y++) {
    const row = [];
    for (let x = 1; x < w - 1; x++) {
      const outPixel = new Float32Array(outC);

      for (let oc = 0; oc < outC; oc++) {
        let sum = 0;
        const k = kernels[oc];

        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            for (let ic = 0; ic < inC; ic++) {
              // Note: Não há ReLU no Decoder, apenas no final
              sum +=
                input[y + ky][x + kx][ic] *
                k[ky + 1][kx + 1][ic];
            }
          }
        }
        outPixel[oc] = sum;
      }

      row.push(outPixel);
    }
    output.push(row);
  }

  return output;
}

// Upsample 2x (Inverso do Downsample 2x do Encoder)
function upsample2x(image) {
  const h = image.length;
  const w = image[0].length;
  const c = image[0][0].length;

  const outH = h * 2;
  const outW = w * 2;
  const out = [];

  for (let y = 0; y < outH; y++) {
    const row = [];
    const inY = Math.floor(y / 2); // Pega o pixel de entrada
    for (let x = 0; x < outW; x++) {
      const inX = Math.floor(x / 2);

      // Simples replicação do pixel
      row.push(image[inY][inX]);
    }
    out.push(row);
  }

  return out;
}

// Desnormaliza pixel de [-1, 1] para [0, 255]
function denormalizePixel(v) {
  const val = (v + 1) / 2 * 255;
  return Math.max(0, Math.min(255, Math.round(val))); // Clamp entre 0 e 255
}


/* =========================================
   2. DECODER ARCHITECTURE
========================================= */

// Kernels para o Decoder (Inversos do Encoder: 16->8 e 8->3)
const DECODER_K1 = randomKernels(8, 16); // Inverso de 8->16
const DECODER_K2 = randomKernels(3, 8);  // Inverso de 3->8

function decodeLatent(latent) {
  let x = latent; // 125x125x16

  // 1. Reverse Conv2 (Latent -> 123x123x8)
  // Nota: Isso é uma aproximação. ConvTranspose seria o correto.
  x = conv3x3(x, DECODER_K1);

  // 2. Reverse Downsample2 (123x123x8 -> 246x246x8)
  x = upsample2x(x);

  // 3. Reverse Conv1 (246x246x8 -> 244x244x3)
  x = conv3x3(x, DECODER_K2);

  // 4. Reverse Downsample1 (244x244x3 -> 488x488x3)
  x = upsample2x(x);

  // A saída é 488x488x3. O Sharp se encarregará de reescalar para 512x512.
  return x;
}


/* =========================================
   3. MAIN
========================================= */

(async () => {
    const LATENT_PATH = "sample_latent.json";
    const OUTPUT_PATH = "generated_image.png";

    if (!fs.existsSync(LATENT_PATH)) {
        console.error(`\n❌ Erro: Arquivo de latente não encontrado: ${LATENT_PATH}.
    Certifique-se de que sample.js rodou com sucesso.`);
        return;
    }

    console.log("📂 Carregando latente de sample_latent.json...");
    const rawData = JSON.parse(fs.readFileSync(LATENT_PATH));

    const [h, w, c] = rawData.shape;

    // Converte o latente carregado do Array JS para Float32Array
    const latent = rawData.latent.map(row =>
        row.map(pixel => convertToFloat32Array(pixel, c))
    );

    console.log(`🛠️ Decodificando latente de ${h}x${w}x${c}...`);

    const decodedImage = decodeLatent(latent);

    // 4. Converter a saída para buffer de imagem PNG
    const finalH = decodedImage.length;
    const finalW = decodedImage[0].length;
    const finalC = decodedImage[0][0].length;

    const buffer = Buffer.alloc(finalH * finalW * finalC);
    let idx = 0;

    for(let y=0; y < finalH; y++){
        for(let x=0; x < finalW; x++){
            for(let ch=0; ch < finalC; ch++){
                // Desnormaliza o pixel para o formato 0-255 (RGB)
                buffer[idx++] = denormalizePixel(decodedImage[y][x][ch]);
            }
        }
    }

    // Usa sharp para criar a imagem e garantir que tenha 512x512
    await sharp(buffer, {
        raw: {
            width: finalW,
            height: finalH,
            channels: finalC
        }
    })
    .resize(512, 512) // Redimensiona para o tamanho original de treino
    .toFile(OUTPUT_PATH);


    console.log(`\n🎉 Imagem gerada com sucesso: ${OUTPUT_PATH}`);
    console.log("⚠️ Lembre-se: A qualidade depende do treino bem-sucedido do Denoiser!");

})();
