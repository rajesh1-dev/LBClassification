import asyncio
import aiohttp
import pandas as pd
import json

# --- CONFIGURATION ---
API_KEY = "5709f65b618c13ab74340b49e54faa99428b6de1"
FILE_TO_PROCESS = "/Users/rajeshparekh/Downloads/records_part_1.csv"  # Run this for each of your 50 files
OUTPUT_FILE = "results_part_1.jsonl"
CONCURRENCY_LIMIT = 1 # Number of simultaneous searches (adjust based on your plan)

# --- KEYWORD LOGIC ---
COMMERCIAL_WORDS = ['commercial', 'industrial', 'office leasing', 'tenant rep', 'warehouse', 'retail property']
RESIDENTIAL_WORDS = ['residential', 'home for sale', 'single family', 'realtor', 'apartment for rent']

def quick_classify(snippet):
    s = snippet.lower()
    is_comm = any(w in s for w in COMMERCIAL_WORDS)
    is_res = any(w in s for w in RESIDENTIAL_WORDS)
    
    if is_comm and not is_res: return "Commercial"
    if is_res and not is_comm: return "Residential"
    return "Ambiguous" # These go to Gemini Batch later

# --- ASYNC ENGINE ---
async def fetch_and_tag(session, record, semaphore):
    async with semaphore:
        name, dba, city, state = record['Entity Name'], record['DBA'], record['City'], record['State']
        payload = {"q": f"{name} {dba} {city} {state} official website", "num": 1}
        headers = {'X-API-KEY': API_KEY, 'Content-Type': 'application/json'}
        
        try:
            async with session.post("https://google.serper.dev/search", json=payload, headers=headers) as resp:
                data = await resp.json()
                result = data.get('organic', [{}])[0]
                url = result.get('link', 'Not Found')
                snippet = result.get('snippet', '')
               
                print("url = " + url)  
                return {
                    "id": record.get('Credential Number', 'unknown'),
                    "url": url,
                    "snippet": snippet,
                    "classification": quick_classify(snippet)
                }
        except Exception as e:
            return {"id": record.get('Credential Number'), "error": str(e)}

async def main():
    df = pd.read_csv(FILE_TO_PROCESS)
    records = df.to_dict('records')
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_and_tag(session, r, semaphore) for r in records]
        
        # Process and save in real-time
        with open(OUTPUT_FILE, 'w') as f:
            for coro in asyncio.as_completed(tasks):
                res = await coro
                f.write(json.dumps(res) + '\n')

if __name__ == "__main__":
    asyncio.run(main())
