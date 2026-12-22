# Changelog

## First GitHub version

Changes from the original [Hugging Face Space](https://huggingface.co/spaces/aamirk4560/RAG_Based_App_QA):

- Fixed wrong answers and crashes: every question added the whole document to the index again, and documents from different users were mixed.
- Sections overlap and end at whole words.
- Answers include page numbers.
- Removed the API key from the code, and replaced the AI model that Groq has shut down.
- Added tests.
