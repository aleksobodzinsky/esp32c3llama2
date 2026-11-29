// ESP32-C3 Llama2.c stories260k (512-token context via int16 KV cache)

#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "stories260K.h"
#include "tok512.h"

// --- Generation Settings ---
const float TEMPERATURE = 0.8f;  // 0.0f = greedy/deterministic, 0.8f = creative
const int MAX_STEPS = 192;       // 192 steps
const float KV_SCALE = 1024.0f;  // Fixed-point scale for int16 KV cache

// --- Transformer Structs ---
typedef struct {
  int dim;
  int hidden_dim;
  int n_layers;
  int n_heads;
  int n_kv_heads;
  int vocab_size;
  int seq_len;
} Config;

typedef struct {
  float* token_embedding_table;
  float* rms_att_weight;
  float* rms_ffn_weight;
  float* wq;
  float* wk;
  float* wv;
  float* wo;
  float* w1;
  float* w2;
  float* w3;
  float* rms_final_weight;
  float* wcls;
} TransformerWeights;

typedef struct {
  float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
  int16_t *key_cache, *value_cache;
} RunState;

typedef struct {
  char* str;
  int id;
} TokenIndex;

// --- Globals ---
Config config;
TransformerWeights weights;
RunState state;

char** vocab;
float* vocab_scores;
TokenIndex* sorted_vocab = NULL;
unsigned int max_token_length;
unsigned long long rng_seed = 1337;

// --- Math & Sampling ---
unsigned int random_u32() {
  rng_seed ^= rng_seed >> 12;
  rng_seed ^= rng_seed << 25;
  rng_seed ^= rng_seed >> 27;
  return (rng_seed * 0x2545F4914F6CDD1DULL) >> 32;
}

float random_f32() {
  return (random_u32() >> 8) / 16777216.0f;
}

void rmsnorm(float* o, float* x, float* weight, int size) {
  float ss = 0.0f;
  for (int j = 0; j < size; j++) ss += x[j] * x[j];
  ss /= size;
  ss += 1e-5f;
  ss = 1.0f / sqrtf(ss);
  for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

void softmax(float* x, int size) {
  float max_val = x[0];
  for (int i = 1; i < size; i++)
    if (x[i] > max_val) max_val = x[i];
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  for (int i = 0; i < size; i++) x[i] /= sum;
}

void matmul(float* xout, float* x, float* w, int n, int d) {
  for (int i = 0; i < d; i++) {
    float val = 0.0f;
    float* row = w + i * n;
    for (int j = 0; j < n; j++) val += row[j] * x[j];
    xout[i] = val;
  }
}

int sample_argmax(float* probs, int n) {
  int max_i = 0;
  float max_p = probs[0];
  for (int i = 1; i < n; i++) {
    if (probs[i] > max_p) {
      max_p = probs[i];
      max_i = i;
    }
  }
  return max_i;
}

int sample_mult(float* probs, int n, float coin) {
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += probs[i];
    if (coin < cdf) return i;
  }
  return n - 1;
}

int sample(float* logits, float temperature) {
  if (temperature == 0.0f) {
    return sample_argmax(logits, config.vocab_size);
  }
  for (int q = 0; q < config.vocab_size; q++) logits[q] /= temperature;
  softmax(logits, config.vocab_size);
  return sample_mult(logits, config.vocab_size, random_f32());
}

// --- Transformer Forward Pass ---
float* forward(int token, int pos) {
  int dim = config.dim;
  int kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
  int kv_mul = config.n_heads / config.n_kv_heads;
  int hidden_dim = config.hidden_dim;
  int head_size = dim / config.n_heads;
  const float inv_kv_scale = 1.0f / KV_SCALE;

  memcpy(state.x, weights.token_embedding_table + token * dim, dim * sizeof(float));

  for (int l = 0; l < config.n_layers; l++) {
    rmsnorm(state.xb, state.x, weights.rms_att_weight + l * dim, dim);

    int loff = l * config.seq_len * kv_dim;
    int16_t* k_cache_pos = state.key_cache + loff + pos * kv_dim;
    int16_t* v_cache_pos = state.value_cache + loff + pos * kv_dim;

    matmul(state.q, state.xb, weights.wq + l * dim * dim, dim, dim);
    matmul(state.k, state.xb, weights.wk + l * dim * kv_dim, dim, kv_dim);
    matmul(state.v, state.xb, weights.wv + l * dim * kv_dim, dim, kv_dim);

    for (int i = 0; i < dim; i += 2) {
      int head_dim = i % head_size;
      float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
      float val = pos * freq;
      float fcr = cosf(val), fci = sinf(val);
      int rotn = i < kv_dim ? 2 : 1;
      for (int v = 0; v < rotn; v++) {
        float* vec = v == 0 ? state.q : state.k;
        float v0 = vec[i], v1 = vec[i + 1];
        vec[i] = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
      }
    }

    // Quantize current step's K and V into int16 cache
    for (int i = 0; i < kv_dim; i++) {
      k_cache_pos[i] = (int16_t)(state.k[i] * KV_SCALE);
      v_cache_pos[i] = (int16_t)(state.v[i] * KV_SCALE);
    }

    for (int h = 0; h < config.n_heads; h++) {
      float* q = state.q + h * head_size;
      float* att = state.att + h * config.seq_len;
      for (int t = 0; t <= pos; t++) {
        int16_t* k = state.key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        float score = 0.0f;
        for (int i = 0; i < head_size; i++) score += q[i] * ((float)k[i] * inv_kv_scale);
        att[t] = score / sqrtf(head_size);
      }
      softmax(att, pos + 1);

      float* xb = state.xb + h * head_size;
      memset(xb, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        int16_t* v = state.value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        float a = att[t];
        for (int i = 0; i < head_size; i++) xb[i] += a * ((float)v[i] * inv_kv_scale);
      }
    }

    matmul(state.xb2, state.xb, weights.wo + l * dim * dim, dim, dim);
    for (int i = 0; i < dim; i++) state.x[i] += state.xb2[i];

    rmsnorm(state.xb, state.x, weights.rms_ffn_weight + l * dim, dim);
    matmul(state.hb, state.xb, weights.w1 + l * dim * hidden_dim, dim, hidden_dim);
    matmul(state.hb2, state.xb, weights.w3 + l * dim * hidden_dim, dim, hidden_dim);

    for (int i = 0; i < hidden_dim; i++) {
      float val = state.hb[i];
      val *= (1.0f / (1.0f + expf(-val)));
      state.hb[i] = val * state.hb2[i];
    }

    matmul(state.xb, state.hb, weights.w2 + l * hidden_dim * dim, hidden_dim, dim);
    for (int i = 0; i < dim; i++) state.x[i] += state.xb[i];
  }

  rmsnorm(state.x, state.x, weights.rms_final_weight, dim);
  matmul(state.logits, state.x, weights.wcls, dim, config.vocab_size);
  return state.logits;
}

// --- BPE Tokenizer ---
int compare_tokens(const void* a, const void* b) {
  return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

int str_lookup(char* str, TokenIndex* sorted_vocab, int vocab_size) {
  TokenIndex tok = { .str = str };
  TokenIndex* res = (TokenIndex*)bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
  return res != NULL ? res->id : -1;
}

void encode(char* text, int* tokens, int* n_tokens) {
  if (sorted_vocab == NULL) {
    sorted_vocab = (TokenIndex*)malloc(config.vocab_size * sizeof(TokenIndex));
    for (int i = 0; i < config.vocab_size; i++) {
      sorted_vocab[i].str = vocab[i];
      sorted_vocab[i].id = i;
    }
    qsort(sorted_vocab, config.vocab_size, sizeof(TokenIndex), compare_tokens);
  }

  char* str_buffer = (char*)malloc((max_token_length * 2 + 3) * sizeof(char));
  size_t str_len = 0;
  *n_tokens = 0;
  tokens[(*n_tokens)++] = 1; // BOS token

  if (*text != '\0') {
    int dummy_prefix = str_lookup((char*)" ", sorted_vocab, config.vocab_size);
    if (dummy_prefix != -1) tokens[(*n_tokens)++] = dummy_prefix;
  }

  for (char* c = text; *c != '\0'; c++) {
    if ((*c & 0xC0) != 0x80) str_len = 0;
    str_buffer[str_len++] = *c;
    str_buffer[str_len] = '\0';

    if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;

    int id = str_lookup(str_buffer, sorted_vocab, config.vocab_size);
    if (id != -1) {
      tokens[(*n_tokens)++] = id;
    } else {
      for (size_t i = 0; i < str_len; i++) {
        tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
      }
    }
    str_len = 0;
  }

  // Merge BPE pairs
  while (true) {
    float best_score = -1e10f;
    int best_id = -1;
    int best_idx = -1;

    for (int i = 0; i < (*n_tokens - 1); i++) {
      sprintf(str_buffer, "%s%s", vocab[tokens[i]], vocab[tokens[i + 1]]);
      int id = str_lookup(str_buffer, sorted_vocab, config.vocab_size);
      if (id != -1 && vocab_scores[id] > best_score) {
        best_score = vocab_scores[id];
        best_id = id;
        best_idx = i;
      }
    }

    if (best_idx == -1) break;
    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
      tokens[i] = tokens[i + 1];
    }
    (*n_tokens)--;
  }
  free(str_buffer);
}

char* decode(int prev_token, int token) {
  char* piece = vocab[token];
  if (prev_token == 1 && *piece == ' ') piece++;
  unsigned char byte_val;
  if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
    static char byte_piece[2];
    *byte_piece = (char)byte_val;
    *(byte_piece + 1) = '\0';
    piece = byte_piece;
  }
  return piece;
}


// --- Initialization ---
bool init_model() {
  const uint8_t* ptr = stories260K_bin;
  memcpy(&config, ptr, sizeof(Config));
  bool shared_weights = config.vocab_size > 0;
  config.vocab_size = abs(config.vocab_size);
  int file_seq_len = config.seq_len;
  config.seq_len = MAX_STEPS;

  float* w = (float*)(ptr + sizeof(Config));
  int head_size = config.dim / config.n_heads;
  uint64_t n_layers = config.n_layers;

  weights.token_embedding_table = w;
  w += config.vocab_size * config.dim;
  weights.rms_att_weight = w;
  w += n_layers * config.dim;
  weights.wq = w;
  w += n_layers * config.dim * (config.n_heads * head_size);
  weights.wk = w;
  w += n_layers * config.dim * (config.n_kv_heads * head_size);
  weights.wv = w;
  w += n_layers * config.dim * (config.n_kv_heads * head_size);
  weights.wo = w;
  w += n_layers * (config.n_heads * head_size) * config.dim;
  weights.rms_ffn_weight = w;
  w += n_layers * config.dim;
  weights.w1 = w;
  w += n_layers * config.dim * config.hidden_dim;
  weights.w2 = w;
  w += n_layers * config.hidden_dim * config.dim;
  weights.w3 = w;
  w += n_layers * config.dim * config.hidden_dim;
  weights.rms_final_weight = w;
  w += config.dim;
  w += file_seq_len * head_size / 2;
  w += file_seq_len * head_size / 2;
  weights.wcls = shared_weights ? weights.token_embedding_table : w;
  int kv_dim = (config.dim * config.n_kv_heads) / config.n_heads;
  state.x = (float*)calloc(config.dim, sizeof(float));
  state.xb = (float*)calloc(config.dim, sizeof(float));
  state.xb2 = (float*)calloc(config.dim, sizeof(float));
  state.hb = (float*)calloc(config.hidden_dim, sizeof(float));
  state.hb2 = (float*)calloc(config.hidden_dim, sizeof(float));
  state.q = (float*)calloc(config.dim, sizeof(float));
  state.k = (float*)calloc(kv_dim, sizeof(float));
  state.v = (float*)calloc(kv_dim, sizeof(float));
  state.key_cache = (int16_t*)calloc(n_layers * config.seq_len * kv_dim, sizeof(int16_t));
  state.value_cache = (int16_t*)calloc(n_layers * config.seq_len * kv_dim, sizeof(int16_t));
  state.att = (float*)calloc(config.n_heads * config.seq_len, sizeof(float));
  state.logits = (float*)calloc(config.vocab_size, sizeof(float));
  return state.x && state.xb && state.xb2 && state.hb && state.hb2 && state.q && state.k && state.v && state.key_cache && state.value_cache && state.att && state.logits;
}
bool init_tokenizer() {
  const uint8_t* ptr = tok512_bin;
  size_t offset = 0;
  vocab = (char**)malloc(config.vocab_size * sizeof(char*));
  vocab_scores = (float*)malloc(config.vocab_size * sizeof(float));
  memcpy(&max_token_length, ptr + offset, sizeof(int));
  offset += sizeof(int);
  for (int i = 0; i < config.vocab_size; i++) {
    memcpy(&vocab_scores[i], ptr + offset, sizeof(float));
    offset += sizeof(float);
    int len;
    memcpy(&len, ptr + offset, sizeof(int));
    offset += sizeof(int);
    vocab[i] = (char*)malloc(len + 1);
    memcpy(vocab[i], ptr + offset, len);
    vocab[i][len] = '\0';
    offset += len;
  }
  return true;
}
void generate(char* prompt) {
  int* prompt_tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));
  int num_prompt_tokens = 0;
  encode(prompt, prompt_tokens, &num_prompt_tokens);

  rng_seed = millis() ^ esp_random();
  unsigned long start_ms = millis();
  int next;
  int token = *prompt_tokens;
  int pos = 0;

  while (pos < MAX_STEPS) {
    float* logits = forward(token, pos);

    if (pos < num_prompt_tokens - 1) {
      next = prompt_tokens[pos + 1];
    } else {
      next = sample(logits, TEMPERATURE);
    }
    pos++;

    if (next == 1) break; // EOS token
    Serial.print(decode(token, next));
    token = next;

    yield(); // Keep ESP32-C3 watchdog happy
  }

  free(prompt_tokens);
  float elapsed_s = (millis() - start_ms) / 1000.0f;
  Serial.printf("\n\n[Done: %d tokens in %.2fs (%.2f tok/s)]\n", pos, elapsed_s, pos / elapsed_s);
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n ESP32-C3 Llama2.c stories260k - 192 ctx ");

  if (!init_model() || !init_tokenizer()) {
    Serial.println("Failed to allocate SRAM!");
    while (1) delay(1000);
  }

  Serial.printf("Ready! Free SRAM: %d bytes\n", ESP.getFreeHeap());
  Serial.println("Type a story starter (or press Enter for random) and hit Send:\n");
}

void loop() {
  if (Serial.available()) {
    String input = Serial.readStringUntil('\n');
    input.trim();

    char* prompt = (char*)input.c_str();

    Serial.print("> ");
    Serial.println(*prompt == '\0' ? "(random story)" : prompt);
    generate(prompt);
    Serial.println("\nEnter another prompt:");
  }
}
