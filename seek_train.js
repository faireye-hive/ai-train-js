// debug_denoiser_fixed.js

import fs from "fs";

/* =========================================
   1. CONFIG & HYPERPARAMS (AJUSTADO)
========================================= */
const CONFIG = {
  lr: 0.0005,          // REDUZIDO para maior estabilidade
  momentum: 0.9,      
  epochs: 10,           // REDUZIDO para debug
  batchSize: 1,
  channels: 0
};

const CLAMP_VALUE = 0.1;  // REDUZIDO
const GRAD_CLIP = 1.0;    // NOVO: clip de gradiente

/* =========================================
   2. MATH UTILS (CORRIGIDOS)
========================================= */

function heInit(fanIn) {
  const scale = Math.sqrt(2.0 / fanIn);
  return (Math.random() - 0.5) * 2 * scale * 0.1; // Mais conservador
}

function clampMaxActivation(v, max = 3.0) {
    return Math.max(Math.min(v, max), -max);
}

function convertToFloat32Array(channelObject, c) {
    const arr = new Float32Array(c);
    for (let i = 0; i < c; i++) {
        arr[i] = channelObject[String(i)] || 0;
    }
    return arr;
}

function zeroPad(input) {
  const h = input.length;
  const w = input[0].length;
  const c = input[0][0].length;

  const padded = new Array(h + 2);
  
  for (let y = 0; y < h + 2; y++) {
    padded[y] = new Array(w + 2);
    for (let x = 0; x < w + 2; x++) {
      if (y === 0 || y === h + 1 || x === 0 || x === w + 1) {
        padded[y][x] = new Float32Array(c);
      } else {
        padded[y][x] = input[y - 1][x - 1];
      }
    }
  }
  
  return padded;
}

function leakyRelu(x, alpha = 0.01) {
    return x >= 0 ? x : alpha * x;
}

function leakyReluGrad(x, alpha = 0.01) {
    return x >= 0 ? 1 : alpha;
}

// NOVA FUNÇÃO: Clip de gradiente
function clipGradient(grad, maxNorm = GRAD_CLIP) {
    let sumSq = 0;
    const flat = grad.flat(Infinity);
    for (const v of flat) sumSq += v * v;
    const norm = Math.sqrt(sumSq);
    if (norm > maxNorm) {
        const scale = maxNorm / norm;
        return grad.map(layer => layer.map(row => 
            row.map(val => val * scale)
        ));
    }
    return grad;
}

/* =========================================
   3. LAYERS (CORRIGIDOS)
========================================= */

class TimeEmbedding {
    constructor(channels) {
        this.c = channels;
        this.w = new Float32Array(channels).fill(0.01);
        this.b = new Float32Array(channels).fill(0);
        
        this.gw = new Float32Array(channels).fill(0);
        this.gb = new Float32Array(channels).fill(0);
        this.vw = new Float32Array(channels).fill(0);
        this.vb = new Float32Array(channels).fill(0);
    }

    forward(input, t) {
        this.input = input;
        this.t = t;
        
        const emb = new Float32Array(this.c);
        for(let i = 0; i < this.c; i++) {
            emb[i] = this.w[i] * t + this.b[i];
        }

        const output = input.map(row =>
            row.map(px => {
                const newPx = new Float32Array(this.c);
                for(let c = 0; c < this.c; c++) {
                    newPx[c] = px[c] + emb[c];
                }
                return newPx;
            })
        );
        
        return output;
    }

    backward(gradOut) {
        this.gw.fill(0);
        this.gb.fill(0);
        
        const h = gradOut.length;
        const w = gradOut[0].length;

        for(let y = 0; y < h; y++) {
            for(let x = 0; x < w; x++) {
                for(let c = 0; c < this.c; c++) {
                    const g = gradOut[y][x][c];
                    this.gw[c] += g * this.t;
                    this.gb[c] += g;
                }
            }
        }

        // Clip de gradiente
        for(let c = 0; c < this.c; c++) {
            if (this.gw[c] > GRAD_CLIP) this.gw[c] = GRAD_CLIP;
            if (this.gw[c] < -GRAD_CLIP) this.gw[c] = -GRAD_CLIP;
            if (this.gb[c] > GRAD_CLIP) this.gb[c] = GRAD_CLIP;
            if (this.gb[c] < -GRAD_CLIP) this.gb[c] = -GRAD_CLIP;
        }

        return gradOut;
    }

    update() {
        for(let c = 0; c < this.c; c++) {
            // Verificação robusta de NaN
            if (!isFinite(this.gw[c])) this.gw[c] = 0;
            if (!isFinite(this.gb[c])) this.gb[c] = 0;
            
            this.vw[c] = CONFIG.momentum * this.vw[c] - CONFIG.lr * this.gw[c];
            this.vb[c] = CONFIG.momentum * this.vb[c] - CONFIG.lr * this.gb[c];
            
            // Clamping
            this.vw[c] = Math.max(-CLAMP_VALUE, Math.min(CLAMP_VALUE, this.vw[c]));
            this.vb[c] = Math.max(-CLAMP_VALUE, Math.min(CLAMP_VALUE, this.vb[c]));
            
            this.w[c] += this.vw[c];
            this.b[c] += this.vb[c];
            
            // Garantir que pesos sejam finitos
            if (!isFinite(this.w[c])) this.w[c] = 0.01;
            if (!isFinite(this.b[c])) this.b[c] = 0;
        }
    }
}

class Conv3x3 {
    constructor(inC, outC) {
        this.inC = inC;
        this.outC = outC;
        const fanIn = 3 * 3 * inC;

        this.filters = Array.from({ length: outC }, () =>
            Array.from({ length: 3 }, () =>
                Array.from({ length: 3 }, () =>
                    Float32Array.from({ length: inC }, () => heInit(fanIn))
                )
            )
        );

        this.velocity = this.filters.map(k =>
            k.map(r => r.map(w => new Float32Array(w.length).fill(0)))
        );
        
        this.gradK = null;
        this.maxAbsGrad = 0;
        this.maxAbsVelocity = 0;
    }

    forward(input) {
        this.input = input;
        this.paddedInput = zeroPad(input);
        const h = this.paddedInput.length;
        const w = this.paddedInput[0].length;
        const outH = h - 2;
        const outW = w - 2;

        const output = new Array(outH);
        
        for (let y = 0; y < outH; y++) {
            const row = new Array(outW);
            for (let x = 0; x < outW; x++) {
                const pixel = new Float32Array(this.outC);
                
                for (let oc = 0; oc < this.outC; oc++) {
                    let sum = 0;
                    const k = this.filters[oc];
                    
                    for (let ky = 0; ky < 3; ky++) {
                        for (let kx = 0; kx < 3; kx++) {
                            const inVal = this.paddedInput[y + ky][x + kx];
                            const kVal = k[ky][kx];
                            for (let ic = 0; ic < this.inC; ic++) {
                                sum += inVal[ic] * kVal[ic];
                            }
                        }
                    }
                    pixel[oc] = sum;
                }
                row[x] = pixel;
            }
            output[y] = row;
        }
        
        return output;
    }

    backward(gradOut) {
        const outH = gradOut.length;
        const outW = gradOut[0].length;

        // Inicializar gradientes
        const gradK = this.filters.map(k =>
            k.map(r => r.map(w => new Float32Array(w.length).fill(0)))
        );

        const gradInPadded = this.paddedInput.map(row =>
            row.map(px => new Float32Array(px.length).fill(0))
        );

        // Calcular gradientes
        for (let y = 0; y < outH; y++) {
            for (let x = 0; x < outW; x++) {
                for (let oc = 0; oc < this.outC; oc++) {
                    const g = gradOut[y][x][oc];
                    
                    for (let ky = 0; ky < 3; ky++) {
                        for (let kx = 0; kx < 3; kx++) {
                            for (let ic = 0; ic < this.inC; ic++) {
                                const grad = this.paddedInput[y + ky][x + kx][ic] * g;
                                gradK[oc][ky][kx][ic] += grad;
                                gradInPadded[y + ky][x + kx][ic] += this.filters[oc][ky][kx][ic] * g;
                            }
                        }
                    }
                }
            }
        }

        // Clip de gradiente do kernel
        let maxAbsGrad = 0;
        for (let oc = 0; oc < this.outC; oc++) {
            for (let ky = 0; ky < 3; ky++) {
                for (let kx = 0; kx < 3; kx++) {
                    for (let ic = 0; ic < this.inC; ic++) {
                        if (gradK[oc][ky][kx][ic] > GRAD_CLIP) {
                            gradK[oc][ky][kx][ic] = GRAD_CLIP;
                        } else if (gradK[oc][ky][kx][ic] < -GRAD_CLIP) {
                            gradK[oc][ky][kx][ic] = -GRAD_CLIP;
                        }
                        maxAbsGrad = Math.max(maxAbsGrad, Math.abs(gradK[oc][ky][kx][ic]));
                    }
                }
            }
        }
        
        this.gradK = gradK;
        this.maxAbsGrad = maxAbsGrad;

        // Extrair gradiente da entrada (remover padding)
        const gradIn = [];
        for(let y = 1; y < gradInPadded.length - 1; y++) {
            const row = [];
            for(let x = 1; x < gradInPadded[0].length - 1; x++) {
                row.push(gradInPadded[y][x]);
            }
            gradIn.push(row);
        }
        
        return gradIn;
    }

    update() {
        let maxAbsVelocity = 0;
        
        for (let oc = 0; oc < this.outC; oc++) {
            for (let ky = 0; ky < 3; ky++) {
                for (let kx = 0; kx < 3; kx++) {
                    for (let ic = 0; ic < this.inC; ic++) {
                        let grad = this.gradK[oc][ky][kx][ic];
                        
                        // Verificação robusta
                        if (!isFinite(grad)) grad = 0;
                        
                        // Atualizar velocidade com momentum
                        this.velocity[oc][ky][kx][ic] = 
                            CONFIG.momentum * this.velocity[oc][ky][kx][ic] - 
                            CONFIG.lr * grad;
                        
                        // Clamping
                        this.velocity[oc][ky][kx][ic] = 
                            Math.max(-CLAMP_VALUE, Math.min(CLAMP_VALUE, this.velocity[oc][ky][kx][ic]));
                        
                        maxAbsVelocity = Math.max(maxAbsVelocity, Math.abs(this.velocity[oc][ky][kx][ic]));
                        
                        // Atualizar peso
                        this.filters[oc][ky][kx][ic] += this.velocity[oc][ky][kx][ic];
                        
                        // Garantir que peso seja finito
                        if (!isFinite(this.filters[oc][ky][kx][ic])) {
                            this.filters[oc][ky][kx][ic] = heInit(3*3*this.inC);
                        }
                    }
                }
            }
        }
        
        this.maxAbsVelocity = maxAbsVelocity;
        this.gradK = null; // Resetar gradiente
    }
}

/* =========================================
   4. MODEL (COMPLETAMENTE CORRIGIDO)
========================================= */

class Denoiser {
    constructor(channels) {
        this.channels = channels;
        
        this.timeEmb = new TimeEmbedding(channels);
        this.conv1 = new Conv3x3(channels, channels);
        this.conv2 = new Conv3x3(channels, channels);
        this.conv3 = new Conv3x3(channels, channels);
        
        // Cache para backward
        this.h1_raw = null;
        this.h2_raw = null;
    }

    forward(x, t) {
        const tVal = t !== undefined ? t : 0.5;
        
        // Camada 1: Time embedding + Conv1
        const x_emb = this.timeEmb.forward(x, tVal);
        this.h1_raw = this.conv1.forward(x_emb);
        
        // Ativação Leaky ReLU + Clamp
        this.h1_relu = this.h1_raw.map(row => 
            row.map(px => 
                px.map(v => {
                    const activated = leakyRelu(v);
                    return clampMaxActivation(activated);
                })
            )
        );
        
        // Camada 2: Conv2
        this.h2_raw = this.conv2.forward(this.h1_relu);
        
        // Ativação
        this.h2_relu = this.h2_raw.map(row => 
            row.map(px => 
                px.map(v => {
                    const activated = leakyRelu(v);
                    return clampMaxActivation(activated);
                })
            )
        );
        
        // Camada 3: Conv3 (saída)
        this.out = this.conv3.forward(this.h2_relu);
        
        return this.out;
    }

    backward(target) {
        // Gradiente do MSE: 2*(pred - target)
        const gradOut = this.out.map((row, y) =>
            row.map((px, x) =>
                Float32Array.from(px, (v, c) => {
                    const grad = 2 * (v - target[y][x][c]);
                    // Clip imediato do gradiente de saída
                    return Math.max(-GRAD_CLIP, Math.min(GRAD_CLIP, grad));
                })
            )
        );
        
        // Backward através das camadas
        const grad_h2_relu = this.conv3.backward(gradOut);
        
        // Gradiente através da Leaky ReLU (usando valores RAW)
        const grad_h2_raw = grad_h2_relu.map((row, y) =>
            row.map((px, x) =>
                px.map((v, c) => v * leakyReluGrad(this.h2_raw[y][x][c]))
            )
        );
        
        const grad_h1_relu = this.conv2.backward(grad_h2_raw);
        
        const grad_h1_raw = grad_h1_relu.map((row, y) =>
            row.map((px, x) =>
                px.map((v, c) => v * leakyReluGrad(this.h1_raw[y][x][c]))
            )
        );
        
        this.conv1.backward(grad_h1_raw);
        
        // Atualizar pesos
        this.conv3.update();
        this.conv2.update();
        this.conv1.update();
        this.timeEmb.update();
    }
}

/* =========================================
   5. MAIN EXECUTION (COM VERIFICAÇÕES)
========================================= */

(async () => {
    console.log("📂 Carregando dados...");
    
    const rawData = await loadDataStream("noisy_latents.json");
    
    if (!rawData || rawData.length === 0) {
        console.error("❌ Nenhum dado carregado!");
        process.exit(1);
    }
    
    // Detectar canais
    const firstSample = rawData[0];
    if (!firstSample || !firstSample.noisyLatent) {
        console.error("❌ Formato de dados inválido!");
        process.exit(1);
    }
    
    const CHANNELS = Object.keys(firstSample.noisyLatent[0][0]).length;
    CONFIG.channels = CHANNELS;
    
    console.log(`📊 Detectados ${CHANNELS} canais`);
    console.log(`🔄 Convertendo ${rawData.length} amostras...`);
    
    // Converter dados
    for (let i = 0; i < Math.min(100, rawData.length); i++) { // Limitar para debug
        const sample = rawData[i];
        
        sample.noisyLatent = sample.noisyLatent.map(row =>
            row.map(px => convertToFloat32Array(px, CHANNELS))
        );
        
        sample.noise = sample.noise.map(row =>
            row.map(px => convertToFloat32Array(px, CHANNELS))
        );
        
        // Normalizar timestep
        if (sample.timestep !== undefined) {
            sample.t = sample.timestep / 1000.0; // Normalizar para [0, 1]
        } else {
            sample.t = 0.5;
        }
    }
    
    // Usar apenas 100 amostras para debug
    const debugData = rawData.slice(0, 100);
    
    console.log(`🚀 Iniciando treino com ${debugData.length} amostras...`);
    
    const model = new Denoiser(CHANNELS);
    
    for (let epoch = 0; epoch < CONFIG.epochs; epoch++) {
        let totalLoss = 0;
        let sampleCount = 0;
        
        console.log(`\n=== ÉPOCA ${epoch + 1}/${CONFIG.epochs} ===`);
        
        for (let i = 0; i < debugData.length; i++) {
            const sample = debugData[i];
            
            try {
                // Forward pass
                const pred = model.forward(sample.noisyLatent, sample.t);
                
                // Calcular loss
                let loss = 0;
                const h = pred.length;
                const w = pred[0].length;
                
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        for (let c = 0; c < CHANNELS; c++) {
                            const diff = pred[y][x][c] - sample.noise[y][x][c];
                            loss += diff * diff;
                        }
                    }
                }
                
                loss /= (h * w * CHANNELS);
                totalLoss += loss;
                sampleCount++;
                
                // Backward pass
                model.backward(sample.noise);
                
                // Log a cada 10 amostras
                if ((i + 1) % 10 === 0) {
                    console.log(`  Amostra ${i + 1}: Loss = ${loss.toFixed(6)}`);
                }
                
            } catch (err) {
                console.error(`Erro na amostra ${i}:`, err.message);
                continue;
            }
        }
        
        const avgLoss = totalLoss / sampleCount;
        console.log(`\n📊 Loss médio: ${avgLoss.toFixed(6)}`);
        
        if (isNaN(avgLoss) || !isFinite(avgLoss)) {
            console.error("❌ Loss explodiu! Parando treino.");
            break;
        }
    }
    
    console.log("\n✅ Treino completado!");


    // 7. Salvar Modelo (Se o treino for bem-sucedido)

        const serialized = JSON.stringify({
            timeEmb: { w: Array.from(model.timeEmb.w), b: Array.from(model.timeEmb.b) },
            conv1: model.conv1.filters.map(k => k.map(r => r.map(w => Array.from(w)))),
            conv2: model.conv2.filters.map(k => k.map(r => r.map(w => Array.from(w)))),
            conv3: model.conv3.filters.map(k => k.map(r => r.map(w => Array.from(w))))
        });
    
        fs.writeFileSync("denoiser_trained_v2.json", serialized);
        console.log("\n✅ Modelo salvo!");
    
})();

// Função loadDataStream permanece igual
function loadDataStream(filePath) {
    return new Promise((resolve, reject) => {
        const rawData = [];
        // Define 'utf8' para garantir que os chunks sejam strings
        const fileStream = fs.createReadStream(filePath, { encoding: 'utf8' }); 
        
        let buffer = '';
        let totalBytesRead = 0;
        
        console.log("⚡ Iniciando leitura Turbo do stream (Obrigatório para 1GB)...");

        fileStream.on('data', (chunk) => {
            totalBytesRead += chunk.length;
            buffer += chunk;

            // Log de progresso a cada ~10MB (em tempo real)
            if (totalBytesRead % (10 * 1024 * 1024) < chunk.length) {
                const mb = (totalBytesRead / 1024 / 1024).toFixed(1);
                process.stdout.write(`\r🚀 Lendo: ${mb} MB | Amostras extraídas: ${rawData.length}`);
            }

            // OTIMIZAÇÃO: Procura por quebra de linha
            let newlineIndex;
            while ((newlineIndex = buffer.indexOf('\n')) >= 0) {
                const line = buffer.substring(0, newlineIndex).trim();
                buffer = buffer.substring(newlineIndex + 1);

                if (line === '[' || line === ']' || line.length < 10) continue; 

                // Remove vírgula final se existir (ex: "},")
                const cleanLine = line.replace(/,$/, '');

                try {
                    const sample = JSON.parse(cleanLine);
                    rawData.push(sample);
                } catch (e) {
                    // console.error("Skip bad line");
                }
            }
        });

        fileStream.on('end', () => {
            // Processa o buffer restante (se houver)
            if (buffer.trim().length > 10) {
                const cleanLine = buffer.trim().replace(/,$/, '');
                try {
                    const sample = JSON.parse(cleanLine);
                    rawData.push(sample);
                } catch (e) { /* ignore */ }
            }
            console.log(`\n✅ Leitura FINALIZADA! Total de amostras carregadas: ${rawData.length}`);
            resolve(rawData);
        });

        fileStream.on('error', (err) => {
            console.error("\n❌ Erro fatal no stream:", err);
            reject(err);
        });
    });
}