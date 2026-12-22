# HumanPro React frontend

The desktop UI is migrating from egui to React + TypeScript, hosted by Tauri 2.

The pinned `vendor/rapidraw` git submodule is the upstream source reference for the full interface port. HumanPro uses its own Rust backend and processing pipeline; RapidRAW's backend is not substituted.

Install Node.js 22.13 or newer, run `npm install` in this directory, and use `npm run dev` / `npm run build` for the frontend.
