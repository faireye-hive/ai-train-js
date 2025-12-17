import fs from 'fs';
import path from 'path';

// ... [Funções gaussianRandom, createScheduler, addNoise, loadLatentsFromFile, etc. permanecem as mesmas] ...

function gaussianRandom() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function createScheduler(T = 50, betaStart = 0.0001, betaEnd = 0.02) {
  const betas = new Float32Array(T);
  const alphas = new Float32Array(T);
  const alphaBars = new Float32Array(T);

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

function addNoise(latent, t, scheduler) {
  const { alphaBars } = scheduler;

  const sqrtAlphaBar = Math.sqrt(alphaBars[t]);
  const sqrtOneMinus = Math.sqrt(1 - alphaBars[t]);

  const noise = [];
  const noisy = [];

  for (let y = 0; y < latent.length; y++) {
    const noiseRow = [];
    const noisyRow = [];

    for (let x = 0; x < latent[0].length; x++) {
      const c = latent[0][0].length;

      const nPixel = new Float32Array(c);
      const xPixel = new Float32Array(c);

      for (let ch = 0; ch < c; ch++) {
        const eps = gaussianRandom();
        nPixel[ch] = eps;
        xPixel[ch] =
          sqrtAlphaBar * latent[y][x][ch] +
          sqrtOneMinus * eps;
      }

      noiseRow.push(nPixel);
      noisyRow.push(xPixel);
    }

    noise.push(noiseRow);
    noisy.push(noisyRow);
  }

  return {
    noisyLatent: noisy,
    noise: noise
  };
}

// Função para ler o latentes do JSON
function loadLatentsFromFile(filePath) {
  const raw = fs.readFileSync(filePath);
  const latents = JSON.parse(raw);
  return latents;
}

// ----------------------------------------------------
// FUNÇÃO PRINCIPAL CORRIGIDA
// ----------------------------------------------------
async function applyNoiseToLatents(latentsFilePath, noisyLatentsFilePath, T = 50) {
  const latents = loadLatentsFromFile(latentsFilePath);
  const scheduler = createScheduler(T);

  console.log(`\nPreparando para escrever ${latents.length} amostras no stream...`);

  // CRÍTICO: Usa um stream para escrever o arquivo, contornando o limite de string do V8
  const fileStream = fs.createWriteStream(noisyLatentsFilePath);
  fileStream.write('[\n'); // Início do array JSON

  for (let i = 0; i < latents.length; i++) {
    const { file, latent, shape } = latents[i];
    const t = Math.floor(Math.random() * T);
    
    // Processamento do ruído
    const { noisyLatent, noise } = addNoise(latent, t, scheduler);

    // CONVERSÃO CRÍTICA: Transforma Float32Array (saída do addNoise) em Array de números
    const noisyLatentArray = noisyLatent.map(row =>
        row.map(pixel => Array.from(pixel))
    );
    const noiseArray = noise.map(row =>
        row.map(pixel => Array.from(pixel))
    );

    const sampleObject = {
      file,
      shape,
      timestep: t,
      noisyLatent: noisyLatentArray, 
      noise: noiseArray             
    };

    // Stringify APENAS o objeto da amostra atual (que é pequeno)
    const sampleString = JSON.stringify(sampleObject);

    fileStream.write(sampleString);

    if (i < latents.length - 1) {
      fileStream.write(',\n'); // Adiciona vírgula e nova linha (para separar amostras)
    } else {
      fileStream.write('\n'); // Sem vírgula após o último elemento
    }
    
    console.log(`Ruído aplicado a ${file} (timestep ${t})`);
  }

  fileStream.write(']'); // Fim do array JSON
  fileStream.end();

  // Espera o stream terminar antes de finalizar o script
  return new Promise(resolve => {
    fileStream.on('finish', () => {
      console.log(`\n✅ Latentes com ruído salvos em ${noisyLatentsFilePath}`);
      resolve();
    });
  });
}
// Chama a função principal (ajustando os caminhos conforme necessário)
const latentsFilePath = './latents.json';
const noisyLatentsFilePath = './noisy_latents.json';

applyNoiseToLatents(latentsFilePath, noisyLatentsFilePath);
