import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, Route, Routes } from 'react-router-dom'

import { AccessGate } from '@/access/AccessGate'
import { ChatPage } from '@/chat/ChatPage'
import { Gallery } from '@/routes/Gallery'
import { Review } from '@/routes/Review'
import { Evaluation } from '@/routes/Evaluation'
import { Embed } from '@/routes/Embed'
import { Admin } from '@/routes/Admin'
import '@/styles.css'

// The gate wraps the router rather than sitting inside a route: every route
// talks to the API, so there is no page that is meaningfully usable without a
// key. Locally it is a pass-through — `auth_required` is false when no keys are
// configured — so `npm run dev` and the eval harness are unaffected.
ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <BrowserRouter>
      <AccessGate>
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path="/gallery" element={<Gallery />} />
          <Route path="/review" element={<Review />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/embed" element={<Embed />} />
          <Route path="/admin" element={<Admin />} />
        </Routes>
      </AccessGate>
    </BrowserRouter>
  </React.StrictMode>,
)
