#!/usr/bin/env python3
"""
MLX Bridge Server for Niodoo Physics Engine
Loads a model via mlx-lm and exposes logits + embeddings over HTTP.
Rust calls this via localhost:3003.
"""

import json
import sys
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np

import mlx.core as mx
from mlx_lm import load


class ModelState:
    model = None
    tokenizer = None
    model_path = None


def load_model(model_path: str):
    print(f"[MLX Bridge] Loading model: {model_path}", flush=True)
    model, tokenizer = load(model_path)
    ModelState.model = model
    ModelState.tokenizer = tokenizer
    ModelState.model_path = model_path
    print(f"[MLX Bridge] Model loaded successfully!", flush=True)


class BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Quiet logging
        pass

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        request = json.loads(body)

        if self.path == "/tokenize":
            self._handle_tokenize(request)
        elif self.path == "/forward":
            self._handle_forward(request)
        elif self.path == "/embed":
            self._handle_embed(request)
        elif self.path == "/generate_step":
            self._handle_generate_step(request)
        elif self.path == "/decode":
            self._handle_decode(request)
        else:
            self._respond(404, {"error": f"Unknown endpoint: {self.path}"})

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {
                "status": "ok",
                "model": ModelState.model_path,
                "backend": "mlx",
            })
        else:
            self._respond(404, {"error": "Not found"})

    def _handle_tokenize(self, req):
        text = req.get("text", "")
        add_special = req.get("add_special_tokens", True)
        
        # Apply chat template if requested
        if req.get("chat_template", False):
            messages = [{"role": "user", "content": text}]
            text = ModelState.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        
        tokens = ModelState.tokenizer.encode(text, add_special_tokens=add_special)
        self._respond(200, {"token_ids": tokens, "length": len(tokens)})

    def _handle_forward(self, req):
        """Run forward pass, return logits for the last token."""
        token_ids = req.get("token_ids", [])
        if not token_ids:
            self._respond(400, {"error": "No token_ids provided"})
            return

        input_ids = mx.array([token_ids])
        logits = ModelState.model(input_ids)
        
        # Get last token logits
        last_logits = logits[0, -1, :].tolist()
        
        self._respond(200, {
            "logits": last_logits,
            "vocab_size": len(last_logits),
        })

    def _handle_embed(self, req):
        """Get embeddings for token IDs."""
        token_ids = req.get("token_ids", [])
        if not token_ids:
            self._respond(400, {"error": "No token_ids provided"})
            return

        input_ids = mx.array([token_ids])
        
        # Access the embedding layer directly
        if hasattr(ModelState.model, 'model') and hasattr(ModelState.model.model, 'embed_tokens'):
            embeddings = ModelState.model.model.embed_tokens(input_ids)
        elif hasattr(ModelState.model, 'embed_tokens'):
            embeddings = ModelState.model.embed_tokens(input_ids)
        else:
            self._respond(500, {"error": "Cannot find embedding layer"})
            return
        
        # Return mean embedding as list
        mean_emb = embeddings.mean(axis=1)[0].tolist()
        self._respond(200, {
            "embedding": mean_emb,
            "dim": len(mean_emb),
        })

    def _handle_generate_step(self, req):
        """Generate one token with logits returned."""
        token_ids = req.get("token_ids", [])
        temperature = req.get("temperature", 0.7)
        
        if not token_ids:
            self._respond(400, {"error": "No token_ids provided"})
            return

        input_ids = mx.array([token_ids])
        logits = ModelState.model(input_ids)
        last_logits = logits[0, -1, :]
        
        # Sample with temperature
        if temperature > 0:
            scaled = last_logits / temperature
            probs = mx.softmax(scaled)
            next_token = mx.random.categorical(probs).item()
        else:
            next_token = mx.argmax(last_logits).item()
        
        # Decode token
        token_text = ModelState.tokenizer.decode([next_token])
        
        self._respond(200, {
            "token_id": next_token,
            "token_text": token_text,
            "logits": last_logits.tolist(),
        })

    def _handle_decode(self, req):
        """Decode token IDs to text."""
        token_ids = req.get("token_ids", [])
        text = ModelState.tokenizer.decode(token_ids)
        self._respond(200, {"text": text})

    def _respond(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


def main():
    parser = argparse.ArgumentParser(description="MLX Bridge Server for Niodoo")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--port", type=int, default=3003, help="Port to listen on")
    args = parser.parse_args()

    load_model(args.model)

    server = HTTPServer(("127.0.0.1", args.port), BridgeHandler)
    print(f"[MLX Bridge] Listening on http://127.0.0.1:{args.port}", flush=True)
    print(f"[MLX Bridge] Endpoints: /health, /tokenize, /forward, /embed, /generate_step, /decode", flush=True)
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MLX Bridge] Shutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
