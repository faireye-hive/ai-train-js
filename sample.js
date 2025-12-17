import fs from "fs";

/* ================================
   UTILIDADES
================================ */

// Converte objeto JSON {"0": val} para Float32Array (necessário para os pesos)
function convertToFloat32Array(obj) {
    const arr = new Float32Array(Object.keys(obj).length);
    for (const key in obj) {
        arr[key] = obj[key];
    }
    return arr;
}

function relu(x) {
  return x > 0 ? x : 0;
}

// Zero Padding (Copiado do train_denoiser.js para consistência)
function zeroPad(input) {
  const h = input.length;
  const w = input[0].length;
  const c = input[0][0].length;

  const padded = new Array(h + 2);
  padded[0] = Array.from({ length: w + 2 }, () => new Float32Array(c)); // Top

  for (let y = 0; y < h; y++) {
    const row = new Array(w + 2);
    row[0] = new Float32Array(c); // Left
    for (let x = 0; x < w; x++) {
      row[x + 1] = input[y][x];   // Copy
    }
    row[w + 1] = new Float32Array(c); // Right
    padded[y + 1] = row;
  }

  padded[h + 1] = Array.from({ length: w + 2 }, () => new Float32Array(c)); // Bottom

  return padded;
}


/* ================================
   SCHEDULER
================================ */

function createScheduler(T = 50, betaStart = 0.0001, betaEnd = 0.02) {
  // Nota: Usamos Array simples para maior compatibilidade com JSON/Node.js na amostragem
  const betas = [];
  const alphas = [];
  const alphaBars = [];

  for (let t = 0; t < T; t++) {
    betas[t] = betaStart + (betaEnd - betaStart) * (t / (T - 1));
    alphas[t] = 1 - betas[t];
  }

  alphaBars[0] = alphas[0];
  for (let t = 1; t < T; t++) {
    alphaBars[t] = alphaBars[t - 1] * alphas[t];
  }

  return { T, betas, alphas, alphaBars };
}

/* ================================
   GAUSSIAN NOISE
================================ */

function gaussianRandom() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  // Usa ruído gaussiano padrão (mean 0, std 1)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ================================
   DENOISER (FORWARD PASS)
================================ */

function conv3x3(input, kernels) {
  // CRUCIAL: Aplica padding antes da convolução (Same Padding)
  const paddedInput = zeroPad(input);

  const h = paddedInput.length;
  const w = paddedInput[0].length;
  const inC = paddedInput[0][0].length;
  const outC = kernels.length;

  const outH = h - 2;
  const outW = w - 2;

  const out = [];

  // O loop agora itera sobre a dimensão da saída (unpadded)
  for (let y = 0; y < outH; y++) {
    const row = [];
    for (let x = 0; x < outW; x++) {
      const px = new Float32Array(outC);

      for (let oc = 0; oc < outC; oc++) {
        let sum = 0;
        // O loop itera sobre a entrada padded
        for (let ky = 0; ky < 3; ky++) {
          for (let kx = 0; kx < 3; kx++) {
            for (let ic = 0; ic < inC; ic++) {
              sum += paddedInput[y + ky][x + kx][ic] *
                     kernels[oc][ky][kx][ic];
            }
          }
        }
        px[oc] = sum;
      }
      row.push(px);
    }
    out.push(row);
  }
  return out;
}

class Denoiser {
  // Carrega a estrutura correta de pesos do treino
  constructor(data) {
    this.channels = data.conv1[0][0][0].length;

    // 1. Time Embedding
    this.timeEmbW = convertToFloat32Array(data.timeEmb.w);
    this.timeEmbB = convertToFloat32Array(data.timeEmb.b);

    // 2. Convs (reconstroi os Float32Array para os pesos)
    this.k1 = data.conv1.map(k =>
        k.map(r =>
            r.map(w => convertToFloat32Array(w))
        )
    );
    this.k2 = data.conv2.map(k =>
        k.map(r =>
            r.map(w => convertToFloat32Array(w))
        )
    );
  }

  // Recebe o timestep t normalizado (0.0 a 1.0)
  forward(x, t) {
    // 1. Time Embedding (Adiciona a condição t)
    const emb = new Float32Array(this.channels);
    for(let i=0; i<this.channels; i++) emb[i] = this.timeEmbW[i] * t + this.timeEmbB[i];

    const x_emb = x.map(row =>
        row.map(px => {
            const newPx = new Float32Array(this.channels);
            for(let c=0; c<this.channels; c++) newPx[c] = px[c] + emb[c];
            return newPx;
        })
    );

    // 2. Conv 1
    let h = conv3x3(x_emb, this.k1);

    // 3. ReLU
    h = h.map(row => row.map(px => px.map(v => relu(v))));

    // 4. Conv 2 (Output - o ruído predito)
    return conv3x3(h, this.k2);
  }
}

/* ================================
   SAMPLING
================================ */

function createNoiseLatent(h, w, c) {
  // Garante que a entrada seja Float32Array para cálculos rápidos
  return Array.from({ length: h }, () =>
    Array.from({ length: w }, () =>
      Float32Array.from({ length: c }, gaussianRandom)
    )
  );
}

function sample(model, scheduler, shape) {
  let x = createNoiseLatent(shape[0], shape[1], shape[2]);
  const T_MAX = scheduler.T - 1;

  // DDPM Amostragem Reversa
  for (let t = scheduler.T - 1; t >= 0; t--) {
    const t_norm = t / T_MAX; // Timestep normalizado

    // CRÍTICO: Chamar o modelo com o timestep
    const epsHat = model.forward(x, t_norm);

    const a_t = scheduler.alphas[t];
    const ab_t = scheduler.alphaBars[t];
    const one_minus_ab_t = 1 - ab_t;

    // Coeficientes do passo reverso DDPM (simplificado sem ruído para t=0)
    const coef1 = 1 / Math.sqrt(a_t);
    const coef2 = (1 - a_t) / Math.sqrt(one_minus_ab_t);

    // Se t > 0, adicionamos ruído estocástico para melhor diversidade
    const noise_z = (t > 0) ? createNoiseLatent(shape[0], shape[1], shape[2]) : null;
    const beta_t = scheduler.betas[t];
    const sigma_t = Math.sqrt(beta_t); // Usando a variância do beta_t (padrão DDPM)


    for (let y = 0; y < epsHat.length; y++) {
      for (let x2 = 0; x2 < epsHat[0].length; x2++) {
        for (let c = 0; c < epsHat[0][0].length; c++) {
          let x_t_minus_1 =
             coef1 * (x[y][x2][c] - coef2 * epsHat[y][x2][c]);

          if (t > 0) {
              x_t_minus_1 += sigma_t * noise_z[y][x2][c];
          }

          x[y][x2][c] = x_t_minus_1;
        }
      }
    }

    console.log(`Sampling t=${t} / ${T_MAX}`);
  }

  return x;
}

/* ================================
   MAIN
================================ */

// CRÍTICO: Altera o nome do arquivo para o resultado do treino
const MODEL_PATH = "denoiser_trained_v2.json";
if (!fs.existsSync(MODEL_PATH)) {
    console.error(`\n❌ Erro: Arquivo de modelo não encontrado: ${MODEL_PATH}.
    Certifique-se de que train_denoiser.js rodou com sucesso.`);
    process.exit(1);
}

const modelData = JSON.parse(fs.readFileSync(MODEL_PATH));
const model = new Denoiser(modelData);

const scheduler = createScheduler(50);

// Assumindo a dimensão 125x125x16
const latentShape = [125, 125, model.channels];

const result = sample(model, scheduler, latentShape);

// CRÍTICO: Salvar o latent final como Array JS para o JSON funcionar (mesmo erro anterior)
const latentArray = result.map(row =>
    row.map(pixel => Array.from(pixel))
);

fs.writeFileSync("sample_latent.json", JSON.stringify({
  shape: latentShape,
  latent: latentArray
}));

console.log("🎉 Sampling finalizado → sample_latent.json");
