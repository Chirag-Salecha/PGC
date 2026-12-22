# Uploading to GitHub

1. Create an empty repository on github.com (no README or license).
2. In the extracted `PipeOpt` folder:

```bash
git init
git add .
git status          # review the file list
git commit -m "Initial commit: PipeOpt"
git branch -M main
git remote add origin https://github.com/<your-username>/PipeOpt.git
git push -u origin main
```
