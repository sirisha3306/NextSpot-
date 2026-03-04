# Convert Your Streamlit Web App to a Mobile App

Your app runs on **localhost** (your computer). To use it on a phone you need to:
1. **Put the app on the internet** (so the phone can open it), then
2. **Use it like an app** on the phone (browser shortcut or a real app wrapper).

Below are two clear paths. Choose **Path A** for the quickest way, or **Path B** if you want an installable Android app (APK).

---

## Path A: Use on Phone as “Add to Home Screen” (Quick, No APK)

Your phone will open the app in the browser, but from a home-screen icon like an app.

### Step 1: Deploy your Streamlit app online (not localhost)

You need a **public URL** (e.g. `https://your-app.streamlit.app`). Options:

#### Option 1 – Streamlit Community Cloud (free, recommended)

1. Push your project to **GitHub** (create a repo and upload your `batch-4` folder).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **“New app”**.
4. Choose your repo, branch, and set:
   - **Main file path:** `code/GUI.py`
   - (If your repo root is `batch-4`, use `code/GUI.py`; if repo root is the folder that contains `code`, use `code/GUI.py` accordingly.)
5. Click **Deploy**. Wait until the app is live.
6. Copy the URL (e.g. `https://your-repo-name-xxxxx.streamlit.app`). This is your app’s **public URL** (no more localhost).

#### Option 2 – Other hosts (Railway, Render, etc.)

- Create an account on [Railway](https://railway.app) or [Render](https://render.com).
- Create a **Web Service**, connect your GitHub repo, set start command to:
  `streamlit run code/GUI.py --server.port $PORT --server.address 0.0.0.0`
- After deploy, copy the **HTTPS URL** they give you.

### Step 2: Use it on your phone like an app

1. On your **phone**, open the **browser** (Chrome or Safari).
2. Go to the **public URL** you got in Step 1 (e.g. `https://your-app.streamlit.app`).
3. **Add to Home Screen:**
   - **Android (Chrome):** Menu (⋮) → “Add to Home screen” or “Install app”.
   - **iPhone (Safari):** Share → “Add to Home Screen”.
4. Open the app from the new **icon** on your home screen. It will open in a browser but full-screen, like an app.

**Summary for Path A:** Deploy to get a URL → open that URL on phone → Add to Home Screen. No code changes needed in your project for this.

---

## Path B: Build an Installable Android App (APK) That Opens Your App

Here you build a small **Android app** that is just a full-screen browser pointing at your deployed URL. You get an **APK** you can install or share.

**You must complete Step 1 from Path A first** (app must be deployed and have a public HTTPS URL).

### Step 1: Install required tools

1. **Node.js**  
   - Download from [nodejs.org](https://nodejs.org) (LTS) and install.

2. **Android Studio** (for building the APK)  
   - Download from [developer.android.com/studio](https://developer.android.com/studio).  
   - Install and open it. Go to **More Actions → SDK Manager** and install **Android SDK** and **Android SDK Build-Tools**.

3. **Capacitor** (to wrap a web page as an app)  
   - Open a terminal (PowerShell or Command Prompt) and run:
     ```bash
     npm install -g @capacitor/core @capacitor/cli
     ```
   - Then:
     ```bash
     npm install -g @capacitor/android
     ```

### Step 2: Create a minimal “wrapper” web app

1. Create a new folder, e.g. `crime-app-mobile`, and go into it:
   ```bash
   mkdir crime-app-mobile
   cd crime-app-mobile
   ```

2. Initialize a simple project and add Capacitor:
   ```bash
   npm init -y
   npm install @capacitor/core @capacitor/cli
   npx cap init "Nexus Crime Intel" com.nexus.crimeintel
   ```

3. Add the Android platform:
   ```bash
   npm install @capacitor/android
   npx cap add android
   ```

4. Create a single HTML page that opens your **deployed app URL** in full screen:
   - In `crime-app-mobile`, create a folder `www` if it doesn’t exist.
   - Create `www/index.html` with content like below (replace `YOUR_DEPLOYED_APP_URL` with your real URL, e.g. from Streamlit Cloud):

   ```html
   <!DOCTYPE html>
   <html>
   <head>
     <meta charset="UTF-8" />
     <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
     <title>Nexus Crime Intel</title>
     <style>
       body { margin: 0; padding: 0; overflow: hidden; }
       iframe {
         position: fixed;
         top: 0; left: 0;
         width: 100%; height: 100%;
         border: none;
       }
     </style>
   </head>
   <body>
     <iframe src="YOUR_DEPLOYED_APP_URL"></iframe>
   </body>
   </html>
   ```

   Example: if your URL is `https://nexus-crime-xxxxx.streamlit.app`, the line would be:
   ```html
   <iframe src="https://nexus-crime-xxxxx.streamlit.app"></iframe>
   ```

5. Tell Capacitor to use this `www` folder and sync to Android:
   - In `crime-app-mobile`, open `capacitor.config.ts` (or `capacitor.config.json`). Set `webDir` to `"www"` if not already.
   - Run:
     ```bash
     npx cap sync android
     ```

### Step 3: Build the Android app (APK)

1. Open the Android project in Android Studio:
   ```bash
   npx cap open android
   ```
   This opens the `android` folder in Android Studio.

2. In Android Studio:
   - Wait for Gradle sync to finish.
   - Menu: **Build → Build Bundle(s) / APK(s) → Build APK(s)**.
   - When done, click **“locate”** in the notification to find the APK file.

3. The APK is usually under:
   `crime-app-mobile/android/app/build/outputs/apk/debug/app-debug.apk`

4. Copy this APK to your phone and install it (you may need to allow “Install from unknown sources” in phone settings). When you open the app, it will show your Streamlit app in full screen.

**Summary for Path B:** Deploy app (Path A Step 1) → install Node + Android Studio + Capacitor → create wrapper project with `www/index.html` (iframe to your URL) → `cap sync android` → open in Android Studio → Build APK → install APK on phone.

---

## Important notes

- **Your app must be deployed** (public URL). Localhost is only on your computer; the phone cannot open it.
- **Data and model:** On Streamlit Cloud, your data and model files must be in the repo or loaded from a URL; the free tier has memory limits. For large models, consider a paid host or linking to external storage.
- **iOS (iPhone):** Building an iOS app requires a Mac and an Apple Developer account. The “Add to Home Screen” (Path A) works on iPhone without that.

---

## Quick reference

| Goal                         | What to do |
|-----------------------------|------------|
| Use on phone quickly        | Path A: Deploy → open URL on phone → Add to Home Screen |
| Get an installable Android APK | Path B: Deploy + Capacitor wrapper + Build APK in Android Studio |
| Change port on your PC      | Run `streamlit run code/GUI.py --server.port 8502` or use `.streamlit/config.toml` |

If you tell me whether you prefer “Add to Home Screen” or “APK”, I can give you the exact commands and file edits for your repo layout.
