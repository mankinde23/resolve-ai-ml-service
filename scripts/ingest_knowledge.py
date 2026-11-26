import asyncio

from app.rag import ingest_knowledge_base


async def main():
    count = await ingest_knowledge_base()
    print(f"Successfully indexed {count} knowledge chunks.")


if __name__ == "__main__":
    asyncio.run(main())