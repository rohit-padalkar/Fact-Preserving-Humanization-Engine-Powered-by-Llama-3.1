import requests
import time
from pathlib import Path

class Llama31Rewriter:
    def __init__(self, ollama_url="http://localhost:11434"):
        self.model = "llama3.1:8b"
        self.ollama_url = ollama_url
        self.api_endpoint = f"{ollama_url}/api/generate"
        self.min_ratio = 0.95  # Require rewritten chunks to stay within 95% of original length
    
    def chunk_document(self, text, max_chars=3000):
        """Break document into chunks - Llama 3.1 has 128K context so we can use larger chunks"""
        chunks = []
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        current_chunk = []
        current_length = 0
        
        for para in paragraphs:
            para_length = len(para)
            
            if current_length + para_length > max_chars and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return chunks
    
    def create_humanization_prompt(self, text):
        """Aggressive humanization prompt optimized for Llama 3.1"""
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a meticulous human writer. Your rewrites must preserve every fact, figure, qualifier, quote, and nuance exactly as given while sounding unmistakably human. Never shorten or summarize. If unsure, err on the side of being slightly longer than the source.<|eot_id|><|start_header_id|>user<|end_header_id|>

Rewrite the following text with these CRITICAL requirements:

PRESERVE EVERYTHING:
- Capture every detail, statistic, name, qualifier, aside, and implied meaning.
- Keep chronological and logical relationships intact even when reordering sentences.
- Match the original length within ±5%. If that’s not possible, go LONGER, never shorter.

VOICE & STYLE:
- Write like you're explaining to a friend over coffee.
- Use contractions heavily (don't, can't, it's, we're).
- Add personal touches: "I think", "honestly", "here's the thing", "you know what".
- Include natural filler: "actually", "basically", "kind of", "sort of", "pretty much".
- Use conversational transitions: "So", "Anyway", "Now", "Look", "Here's the deal".

SENTENCE STRUCTURE:
- Mix very short punchy sentences with longer meandering ones.
- Start sentences with "And", "But", "Or" sometimes.
- Use fragments occasionally. Like this.
- Add rhetorical questions: "Why does this matter?", "What's the point here?"
- Include parenthetical asides (like this) and em-dashes for emphasis.

NATURAL IMPERFECTIONS:
- Slight redundancy: "...or in other words...", "...what I'm trying to say is..."
- Casual clarifications: "...at least that's how I see it..."
- Personal observations: "In my experience...", "I've noticed that..."
- Natural emphasis: "really", "definitely", "absolutely", "completely"

AVOID (these scream AI):
- Perfect, overly tight summaries.
- Formal transitions: "Moreover", "Furthermore", "In conclusion", "Subsequently".
- Consistent sentence patterns or list-like rhythm.
- Corporate/robotic language.
- Bullet lists or outline structures.

Original text:
{text}

Rewrite this in a genuinely human, conversational voice with natural imperfections:<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return prompt
    
    def create_strict_preserve_prompt(self, text):
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You must rewrite the text exactly preserving EVERY piece of information, numerical value, qualifier, and nuance. Do not condense. The rewritten passage must be at least as long as the original and ideally longer. Sound conversational, but prioritize completeness above all else.<|eot_id|><|start_header_id|>user<|end_header_id|>

Source:
---
{text}
---

Rewrite it with identical meaning, same level of detail, and equal or greater length. Keep it human and conversational but never omit or compress anything.<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

    def _call_model(self, prompt):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.95,      # High creativity
                "top_p": 0.95,            # Diverse word choices
                "top_k": 60,              # Consider more options
                "repeat_penalty": 1.3,    # Avoid repetitive patterns
                "num_ctx": 8192,          # Context window
                "num_predict": 4096       # Max tokens to generate
            }
        }
        response = requests.post(self.api_endpoint, json=payload, timeout=180)
        response.raise_for_status()
        result = response.json()
        rewritten = result.get('response', '').strip()
        return rewritten.replace('<|eot_id|>', '').replace('<|end_of_text|>', '').strip()

    def rewrite_chunk(self, chunk):
        """Send chunk to Ollama for rewriting"""
        prompt = self.create_humanization_prompt(chunk)
        try:
            rewritten = self._call_model(prompt)
        except requests.exceptions.RequestException as e:
            print(f"  ⚠️  Error: {e}")
            return chunk
        
        if not rewritten:
            return chunk

        original_len = len(chunk)
        rewritten_len = len(rewritten)

        if rewritten_len < self.min_ratio * original_len:
            print("  ⚠️  Chunk came back too short; requesting full-detail rewrite.")
            strict_prompt = self.create_strict_preserve_prompt(chunk)
            try:
                retry = self._call_model(strict_prompt)
                if retry and len(retry) >= self.min_ratio * original_len:
                    return retry
                if retry:
                    rewritten = retry  # fall back to retry even if still short
            except requests.exceptions.RequestException as e:
                print(f"  ⚠️  Retry error: {e}")

        return rewritten
    
    def process_document(self, input_file, output_file, chunk_size=3000):
        """Main processing pipeline"""
        print(f"\n{'='*60}")
        print(f"🚀 LLAMA 3.1 8B HUMANIZATION ENGINE")
        print(f"{'='*60}\n")
        
        # Read input
        print(f"📖 Reading: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            original_text = f.read()
        
        print(f"   Original length: {len(original_text):,} characters")
        
        # Chunk document
        print(f"\n✂️  Breaking into chunks (max {chunk_size} chars each)...")
        chunks = self.chunk_document(original_text, max_chars=chunk_size)
        print(f"   Created {len(chunks)} chunks")
        
        # Process each chunk
        print(f"\n🔄 Processing chunks:\n")
        rewritten_chunks = []
        start_time = time.time()
        
        for i, chunk in enumerate(chunks, 1):
            print(f"[{i}/{len(chunks)}] Processing...")
            chunk_start = time.time()
            
            rewritten = self.rewrite_chunk(chunk)
            rewritten_chunks.append(rewritten)
            
            chunk_time = time.time() - chunk_start
            print(f"  ✓ Done in {chunk_time:.1f}s")
            print(f"  Original: {len(chunk)} chars → Rewritten: {len(rewritten)} chars\n")
            
            time.sleep(0.5)  # Brief pause
        
        # Reassemble
        final_text = '\n\n'.join(rewritten_chunks)
        
        # Save output
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(final_text)
        
        elapsed = time.time() - start_time
        
        # Summary
        print(f"\n{'='*60}")
        print(f"✅ COMPLETE!")
        print(f"{'='*60}")
        print(f"📄 Output saved to: {output_file}")
        print(f"📊 Statistics:")
        print(f"   Original:  {len(original_text):,} characters")
        print(f"   Rewritten: {len(final_text):,} characters")
        print(f"   Change:    {((len(final_text) - len(original_text)) / len(original_text) * 100):+.1f}%")
        print(f"⏱️  Total time: {elapsed/60:.1f} minutes")
        print(f"{'='*60}\n")
        
        return final_text


# Example usage
if __name__ == "__main__":
    # Initialize rewriter
    rewriter = Llama31Rewriter()
    
    # Process your document
    rewriter.process_document(
        input_file="The Ultimate Guide to Ethereum_ History, Use Cases, Tools, and More.txt",
        output_file="humanized_The Ultimate Guide to Ethereum_ History, Use Cases, Tools, and More.txt",
        chunk_size=3000  # Adjust based on your document structure
    )