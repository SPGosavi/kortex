export function ArchitectureDiagram() {
  return (
    <figure className="panel arch-figure">
      <svg
        viewBox="0 0 960 400"
        role="img"
        aria-labelledby="arch-diagram-title arch-diagram-desc"
        className="arch-svg"
      >
        <title id="arch-diagram-title">Kortex three-tier system architecture</title>
        <desc id="arch-diagram-desc">
          Next.js web app proxies /api requests to the Node BFF, which coordinates Better Auth,
          Neon Postgres, S3 object storage, Groq or Gemini LLM streaming, and BullMQ plus Redis
          Streams with the Python FastAPI and scikit-learn worker.
        </desc>

        <defs>
          <marker
            id="arrow-rule"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="var(--color-rule-2)" />
          </marker>
          <marker
            id="arrow-amber"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="var(--color-accent)" />
          </marker>
          <marker
            id="arrow-cool"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="var(--color-cool)" />
          </marker>
        </defs>

        {/* Subtle grid background */}
        <rect x="0" y="0" width="960" height="400" fill="var(--color-paper-3)" rx="8" />

        {/* Column zone dividers */}
        <line x1="230" y1="24" x2="230" y2="376" stroke="var(--color-rule)" strokeDasharray="4 4" />
        <line x1="510" y1="24" x2="510" y2="376" stroke="var(--color-rule)" strokeDasharray="4 4" />
        <line x1="735" y1="24" x2="735" y2="376" stroke="var(--color-rule)" strokeDasharray="4 4" />

        {/* Zone headings */}
        <text x="32" y="42" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Edge and UI
        </text>
        <text x="254" y="42" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Node BFF
        </text>
        <text x="534" y="42" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Queue and state
        </text>
        <text x="758" y="42" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Python ML
        </text>

        {/* 1. Browser / Next.js */}
        <rect
          x="32"
          y="88"
          width="174"
          height="112"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-accent)"
          strokeWidth="1.5"
        />
        <text x="48" y="118" fill="var(--color-ink)" fontSize="15" fontWeight="500" fontFamily="var(--font-display)">
          Next.js 16 Web
        </text>
        <text x="48" y="140" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Vercel Hobby proxy
        </text>
        <text x="48" y="164" fill="var(--color-cool)" fontSize="12" fontFamily="var(--font-outlier)">
          /api/* same-origin
        </text>
        <text x="48" y="182" fill="var(--color-muted)" fontSize="11" fontFamily="var(--font-body)">
          HttpOnly cookies + SSE
        </text>

        {/* Public share card */}
        <rect
          x="32"
          y="236"
          width="174"
          height="84"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="48" y="264" fill="var(--color-ink)" fontSize="14" fontWeight="500" fontFamily="var(--font-display)">
          Public showcase
        </text>
        <text x="48" y="286" fill="var(--color-cool)" fontSize="12" fontFamily="var(--font-outlier)">
          / and /s/&lt;token&gt;
        </text>
        <text x="48" y="304" fill="var(--color-muted)" fontSize="11" fontFamily="var(--font-body)">
          Zero-login read-only
        </text>

        {/* 2. Node BFF */}
        <rect
          x="254"
          y="72"
          width="232"
          height="168"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="272" y="102" fill="var(--color-ink)" fontSize="15" fontWeight="500" fontFamily="var(--font-display)">
          Express 5 BFF
        </text>
        <text x="272" y="122" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Render free web service
        </text>
        <line x1="272" y1="136" x2="468" y2="136" stroke="var(--color-rule)" />
        <text x="272" y="156" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          Better Auth + guest sessions
        </text>
        <text x="272" y="176" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          Busboy streaming uploads
        </text>
        <text x="272" y="196" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          SSE progress fan-out
        </text>
        <text x="272" y="218" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          Only writer to Postgres
        </text>

        {/* LLM Gateway */}
        <rect
          x="254"
          y="268"
          width="232"
          height="84"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="272" y="296" fill="var(--color-ink)" fontSize="14" fontWeight="500" fontFamily="var(--font-display)">
          Guarded GenAI
        </text>
        <text x="272" y="316" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Groq + Gemini via AI SDK
        </text>
        <text x="272" y="336" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          JSON recipe steps only
        </text>

        {/* 3. Redis + Postgres + S3 */}
        <rect
          x="534"
          y="72"
          width="178"
          height="92"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-cool)"
        />
        <text x="550" y="98" fill="var(--color-ink)" fontSize="14" fontWeight="500" fontFamily="var(--font-display)">
          Redis Cloud
        </text>
        <text x="550" y="118" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          kortex-profile / train
        </text>
        <text x="550" y="136" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          XADD streams + Last-Event-ID
        </text>
        <text x="550" y="152" fill="var(--color-muted)" fontSize="11" fontFamily="var(--font-body)">
          noeviction + AI cache
        </text>

        <rect
          x="534"
          y="180"
          width="178"
          height="78"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="550" y="206" fill="var(--color-ink)" fontSize="14" fontWeight="500" fontFamily="var(--font-display)">
          Neon Postgres
        </text>
        <text x="550" y="226" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Prisma metadata + recipes
        </text>
        <text x="550" y="244" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          Zero raw DataFrames
        </text>

        <rect
          x="534"
          y="274"
          width="178"
          height="78"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="550" y="300" fill="var(--color-ink)" fontSize="14" fontWeight="500" fontFamily="var(--font-display)">
          S3 Object Store
        </text>
        <text x="550" y="320" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          Supabase / MinIO S3
        </text>
        <text x="550" y="338" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          CSVs + .joblib artifacts
        </text>

        {/* 4. Python ML */}
        <rect
          x="758"
          y="72"
          width="172"
          height="280"
          rx="8"
          fill="var(--color-paper-2)"
          stroke="var(--color-rule-2)"
        />
        <text x="774" y="102" fill="var(--color-ink)" fontSize="15" fontWeight="500" fontFamily="var(--font-display)">
          ML Slim Container
        </text>
        <text x="774" y="122" fill="var(--color-muted)" fontSize="12" fontFamily="var(--font-body)">
          512 MB · EMBED_WORKER
        </text>
        <line x1="774" y1="136" x2="914" y2="136" stroke="var(--color-rule)" />
        <text x="774" y="160" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          FastAPI routers
        </text>
        <text x="774" y="180" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          Python BullMQ worker
        </text>
        <text x="774" y="200" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          Recipe sklearn compiler
        </text>
        <text x="774" y="220" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          k-fold AutoML + CV
        </text>
        <text x="774" y="240" fill="var(--color-ink-2)" fontSize="12" fontFamily="var(--font-body)">
          Auto features + codegen
        </text>
        <line x1="774" y1="262" x2="914" y2="262" stroke="var(--color-rule)" />
        <text x="774" y="286" fill="var(--color-cool)" fontSize="11" fontFamily="var(--font-outlier)">
          Pydantic -&gt; Ajv
        </text>
        <text x="774" y="304" fill="var(--color-muted)" fontSize="11" fontFamily="var(--font-body)">
          Generated TS contracts
        </text>
        <text x="774" y="330" fill="var(--color-accent)" fontSize="11" fontFamily="var(--font-outlier)">
          Auto-wakes on /health
        </text>

        {/* Connectors */}
        {/* Browser -> BFF */}
        <line
          x1="206"
          y1="142"
          x2="250"
          y2="142"
          stroke="var(--color-accent)"
          strokeWidth="1.5"
          markerEnd="url(#arrow-amber)"
        />
        {/* Share -> BFF */}
        <path
          d="M 206 278 L 228 278 L 228 192 L 250 192"
          fill="none"
          stroke="var(--color-rule-2)"
          strokeWidth="1.2"
          markerEnd="url(#arrow-rule)"
        />
        {/* BFF <-> LLM */}
        <line
          x1="370"
          y1="240"
          x2="370"
          y2="264"
          stroke="var(--color-rule-2)"
          strokeWidth="1.2"
          markerEnd="url(#arrow-rule)"
        />
        {/* BFF <-> Redis */}
        <line
          x1="486"
          y1="118"
          x2="530"
          y2="118"
          stroke="var(--color-cool)"
          strokeWidth="1.5"
          markerEnd="url(#arrow-cool)"
        />
        {/* BFF -> Postgres */}
        <path
          d="M 486 168 L 508 168 L 508 218 L 530 218"
          fill="none"
          stroke="var(--color-rule-2)"
          strokeWidth="1.2"
          markerEnd="url(#arrow-rule)"
        />
        {/* BFF -> S3 */}
        <path
          d="M 486 210 L 502 210 L 502 310 L 530 310"
          fill="none"
          stroke="var(--color-rule-2)"
          strokeWidth="1.2"
          markerEnd="url(#arrow-rule)"
        />
        {/* Redis <-> ML */}
        <line
          x1="712"
          y1="118"
          x2="754"
          y2="118"
          stroke="var(--color-cool)"
          strokeWidth="1.5"
          markerEnd="url(#arrow-cool)"
          markerStart="url(#arrow-cool)"
        />
        {/* S3 <-> ML */}
        <line
          x1="712"
          y1="312"
          x2="754"
          y2="312"
          stroke="var(--color-rule-2)"
          strokeWidth="1.2"
          markerEnd="url(#arrow-rule)"
          markerStart="url(#arrow-rule)"
        />
      </svg>
      <figcaption className="arch-caption">
        Claim-check job orchestration: Node BFF streams bytes to S3 and enqueues IDs onto BullMQ;
        Python workers fit sklearn pipelines in a 512 MB container and stream progress back over Redis Streams.
      </figcaption>
    </figure>
  );
}
