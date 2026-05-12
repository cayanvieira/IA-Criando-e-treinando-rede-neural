import tf from '@tensorflow/tfjs';

const cachorros =[
    { nome: "Rex", idade: 5, cor: "preto", manchas: true , porte: "grande"},
    { nome: "Luna", idade: 3, cor: "marrom", manchas: false , porte: "médio"},
    { nome: "Bolt", idade: 1, cor: "branco", manchas: true , porte: "pequeno"},
    { nome: "Maya", idade: 4, cor: "preto", manchas: false , porte: "médio"}
]

// exemplo de vetor de entrada para o modelo, com as características normalizadas e one-hot encoded
// ordem: [idade_normalizada, preto, marrom, branco, manchas_true, manchas_false, porte_grande, porte_médio, porte_pequeno]
// regra de normalização para idade: idade_normalizada = idade - idade_minima / (idade_maxima - idade_minima) 
// idade_minima = 1, idade_maxima = 5 de acordo com os dados de treino

const tensorCachorrosNormalizado = [
    [1, 1, 0, 0, 1, 0, 1, 0, 0], // Rex
    [0.5, 0, 1, 0, 0, 1, 0, 1, 0], // Luna
    [0, 0, 0, 1, 1, 0, 0, 0, 1], // Bolt
    [0.75, 1, 0, 0, 0, 1, 0, 1, 0]  // Maya
]

const labelsCachorros = ["pitbull", "labrador", "poodle", "bulldog"];

const tensorLabelsCachorros = [
    [1, 0, 0, 0], // pitbull - Rex
    [0, 1, 0, 0], // labrador - Luna
    [0, 0, 1, 0], // poodle - Bolt
    [0, 0, 0, 1]  // bulldog - Maya
]

const inputXsCachorros = tf.tensor2d(tensorCachorrosNormalizado);
const outputYsCachorros = tf.tensor2d(tensorLabelsCachorros);

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential();

    model.add(tf.layers.dense({
        inputShape: [9], // 9 características de entrada
        units: 80,  // número de neurônios na camada oculta
        activation: 'relu' // função de ativação para a camada oculta
    }))
    model.add(tf.layers.dense({
        units: 4, // 4 categorias de saída
        activation: 'softmax' // função de ativação para a camada de saída
    }))
    model.compile({
        optimizer: 'adam', // otimizador para ajustar os pesos durante o treinamento
        loss: 'categoricalCrossentropy', // função de perda para classificação multiclasse
        metrics: ['accuracy'] // métrica para avaliar o desempenho do modelo
    })
    await model.fit(inputXs, outputYs, {
        verbose: 0, // não exibe o progresso do treinamento
        epochs: 100, // número de épocas para treinar o modelo
        shuffle: true, // embaralha os dados a cada época para melhorar o treinamento
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                console.log(`Epoch ${epoch + 1}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
            }
        } // o callback onEpochEnd é chamado no final de cada época, permitindo monitorar o progresso do treinamento.
    });

    return model;
}

const model = await trainModel(inputXsCachorros, outputYsCachorros);

const cachorroTeste = { nome: "teste", idade: 2, cor: "marrom", manchas: false , porte: "médio" }

// normalização
// exemplo: idade = 2, idade_maxima = 5 , idade_minima = 1 --> idade - idade_minima / (idade_maxima - idade_minima) = (2-1)/(5-1) = 0.25

const novoCachorroNormalizado = [
    0.25, // idade normalizada
    0,    // preto
    1,    // marrom
    0,    // branco
    0,    // manchas_true
    1,    // manchas_false
    0,    // porte_grande
    1,    // porte_médio
    0     // porte_pequeno
]

async function predict(model,novoCachorroNormalizado) {
    const inputTensor = tf.tensor2d([novoCachorroNormalizado]); //
    const prediction = model.predict(inputTensor);
    const predictedIndex = await prediction.array();
    return predictedIndex[0];
}

const predictResult = await predict(model, novoCachorroNormalizado);

const result = predictResult.map((value, index) => {

    return{
        probabilidade: value.toFixed(2)*100 + ' %',
        raça:labelsCachorros[index]
    }
    
});
for (const r of result) {
    console.log(`Raça: ${r.raça}, Probabilidade: ${r.probabilidade}`);
}

