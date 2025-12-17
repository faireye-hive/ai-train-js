import fs from "fs";
import path from "path";
import sharp from "sharp";

/* ================================
   UTILIDADES
================================ */

function normalizePixel(v) {
  return (v / 255) * 2 - 1; // Normaliza para o intervalo [-1, 1]
}

/* ================================
   IMAGE LOADER
================================ */

async function loadImage(filePath) {
  // Redimensiona para 512x512 e obtém os dados brutos
  const { data, info } = await sharp(filePath)
    .resize(416, 416)
    .raw()
    .toBuffer({ resolveWithObject: true });

  const image = [];
  let idx = 0;

  for (let y = 0; y < info.height; y++) {
    const row = [];
    for (let x = 0; x < info.width; x++) {
      const pixel = new Float32Array(3);
      for (let c = 0; c < 3; c++) {
        pixel[c] = normalizePixel(data[idx++]);
      }
      row.push(pixel);
    }
    image.push(row);
  }

  return image; // [H][W][3] (Float32Array)
}

/* ================================
   DOWNSAMPLE 2x (Average Pooling)
================================ */

function downsample2x(image) {
  const h = image.length;
  const w = image[0].length;
  const c = image[0][0].length;

  const out = [];

  for (let y = 0; y < h; y += 2) {
    const row = [];
    for (let x = 0; x < w; x += 2) {
      const pixel = new Float32Array(c);

      // Soma os 4 pixels
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          for (let ch = 0; ch < c; ch++) {
            pixel[ch] += image[y + dy][x + dx][ch];
          }
        }
      }

      // Calcula a média (divide por 4)
      for (let ch = 0; ch < c; ch++) {
        pixel[ch] /= 4;
      }

      row.push(pixel);
    }
    out.push(row);
  }

  return out;
}

/* ================================
   CONVOLUTION 3x3 (Com ReLU)
================================ */

function conv3x3(input, kernels) {
  const h = input.length;
  const w = input[0].length;
  const inC = input[0][0].length;
  const outC = kernels.length;

  const output = [];

  // Convolução sem padding (reduz H e W em 2)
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
              sum +=
                input[y + ky][x + kx][ic] *
                k[ky + 1][kx + 1][ic];
            }
          }
        }

        outPixel[oc] = Math.max(0, sum); // ReLU
      }

      row.push(outPixel);
    }
    output.push(row);
  }

  return output;
}

/* ================================
   KERNEL GENERATOR
================================ */

function randomKernels(outC, inC) {
  const kernels = [];
  const scale = 0.1;

  for (let oc = 0; oc < outC; oc++) {
    const kernel = [];
    for (let y = 0; y < 3; y++) {
      const row = [];
      for (let x = 0; x < 3; x++) {
        const w = new Float32Array(inC);
        for (let ic = 0; ic < inC; ic++) {
          w[ic] = (Math.random() - 0.5) * scale;
        }
        row.push(w);
      }
      kernel.push(row);
    }
    kernels.push(kernel);
  }

  return kernels;
}

/* ================================
   ENCODER
================================ */

const kernels1 = randomKernels(8, 3);
const kernels2 = randomKernels(16, 8);

function encodeImage(image) {
  // 512x512x3
  let x = downsample2x(image);      // 256×256×3
  x = conv3x3(x, kernels1);         // 254×254×8
  x = downsample2x(x);              // 127×127×8
  x = conv3x3(x, kernels2);         // 125×125×16 (Latent final)
  return x;
}

/* ================================
   DATASET ENCODER (Streaming Corrigido)
================================ */

async function encodeDataset(datasetDir, outputFile) {
  const files = fs.readdirSync(datasetDir);
  const imageFiles = files.filter(f => f.match(/\.(png|jpg|jpeg)$/i));
  const totalFiles = imageFiles.length;
  let processedCount = 0;

  console.log(`\nPreparando para escrever ${totalFiles} latentes no stream...`);

  // CRÍTICO: Usa um stream para escrever o arquivo latents.json
  const fileStream = fs.createWriteStream(outputFile);
  fileStream.write('[\n'); // Início do array JSON

  for (const file of imageFiles) {
    console.log(`Encoding ${file} (${++processedCount}/${totalFiles})...`);

    const image = await loadImage(path.join(datasetDir, file));
    const latent = encodeImage(image);
    
    // Converte o Float32Array (output do encodeImage) para Array JS nativo.
    const latentArray = latent.map(row =>
      row.map(pixel => Array.from(pixel))
    );

    const sampleObject = {
      file,
      shape: [latent.length, latent[0].length, latent[0][0].length],
      latent: latentArray
    };
    
    // Stringify APENAS o objeto da amostra atual (evita o RangeError)
    const sampleString = JSON.stringify(sampleObject);

    fileStream.write(sampleString);

    if (processedCount < totalFiles) {
      fileStream.write(',\n'); // Adiciona vírgula e nova linha
    } else {
      fileStream.write('\n'); // Sem vírgula após o último elemento
    }
  }

  fileStream.write(']'); // Fim do array JSON
  fileStream.end();

  // Espera o stream terminar antes de finalizar o script
  return new Promise(resolve => {
    fileStream.on('finish', () => {
      console.log(`\n✅ Saved ${totalFiles} latents to ${outputFile}`);
      resolve();
    });
  });
}

/* ================================
   MAIN
================================ */

(async () => {
  const datasetDir = "./dataset";
  const outputFile = "latents.json";

  await encodeDataset(datasetDir, outputFile);
})();