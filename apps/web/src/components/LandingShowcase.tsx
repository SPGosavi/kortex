"use client";

import { motion } from "framer-motion";
import {
  ArrowUpRight,
  Code2,
  FlaskConical,
  GitBranch,
  Layers,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { ArchitectureDiagram } from "@/components/ArchitectureDiagram";
import { KortexMark } from "@/components/KortexMark";
import { Spinner } from "@/components/states";
import { authClient } from "@/lib/auth-client";
import type { Mode } from "@/lib/mode";

const WORKFLOW_STEPS = [
  {
    icon: Upload,
    title: "Profile",
    detail: "Sniffs delimiters, detects semantic types, and flags ID or target-leakage columns.",
  },
  {
    icon: Sparkles,
    title: "Clean & engineer",
    detail: "AI and CV-checked feature steps land as pending diffs you accept or reject.",
  },
  {
    icon: FlaskConical,
    title: "Train in CV",
    detail: "Runs k-fold cross-validation per candidate and streams results live over SSE.",
  },
  {
    icon: SlidersHorizontal,
    title: "Choose the winner",
    detail: "Inspect fold scores, confusion matrices, and feature importance before picking.",
  },
  {
    icon: Code2,
    title: "Predict & export",
    detail: "Score rows in-browser or download .joblib, predict.py, notebook, and Dockerfile.",
  },
  {
    icon: GitBranch,
    title: "Share read-only",
    detail: "Mint a public /s/ link so reviewers see lineage and metrics with zero login.",
  },
] as const;

export function LandingShowcase({ signedIn }: { signedIn: boolean }) {
  const router = useRouter();
  const [previewMode, setPreviewMode] = useState<Mode>("simple");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const launchDemo = async () => {
    if (signedIn) {
      router.push("/projects");
      return;
    }
    setBusy(true);
    setError(null);
    const { error: authErr } = await authClient.signIn.anonymous();
    if (authErr) {
      setBusy(false);
      setError(authErr.message ?? "Could not start guest session. Try signing in instead.");
      return;
    }
    router.push("/projects");
    router.refresh();
  };

  return (
    <div className="landing">
      <header className="topbar">
        <div className="container topbar__inner">
          <Link href="/" className="wordmark wordmark--hero">
            <KortexMark size={30} />
            <span>Kortex</span>
          </Link>
          <nav className="landing-nav" aria-label="Sections">
            <a href="#workflow">Workflow</a>
            <a href="#architecture">Architecture</a>
            <Link href="/s/demo">Sample run</Link>
          </nav>
          <div className="topbar__end">
            {signedIn ? (
              <Link href="/projects" className="btn btn--primary">
                Open projects
              </Link>
            ) : (
              <>
                <Link href="/sign-in" className="btn btn--quiet">
                  Sign in
                </Link>
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => void launchDemo()}
                  disabled={busy}
                  aria-busy={busy}
                >
                  {busy ? <Spinner /> : <Play size={14} aria-hidden="true" />}
                  Launch live demo
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="container main">
        <section className="hero" aria-labelledby="hero-title">
          <div className="hero__copy">
            <h1 id="hero-title">AutoML where you inspect every step.</h1>
            <p className="lead">
              Upload a spreadsheet, review every cleaning step, and choose the winning model.
            </p>
            <div className="hero__actions">
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => void launchDemo()}
                disabled={busy}
                aria-busy={busy}
              >
                {busy ? <Spinner /> : <Play size={14} aria-hidden="true" />}
                {signedIn ? "Open workspace" : "Launch live demo (Guest)"}
              </button>
              <Link href="/s/demo" className="btn">
                Inspect sample run
                <ArrowUpRight size={15} aria-hidden="true" />
              </Link>
            </div>
            {error && (
              <p className="field__help field__help--error" role="alert">
                {error}
              </p>
            )}
          </div>

          <div className="panel hero__workbench" aria-label="Interactive Simple and Learn mode preview">
            <div className="workbench__head">
              <div>
                <span className="workbench__title">Iris.csv</span>
                <span className="measured">150 rows, target Species</span>
              </div>
              <div className="switch" role="radiogroup" aria-label="Preview detail mode">
                <label>
                  <input
                    type="radio"
                    name="landing-mode"
                    value="simple"
                    checked={previewMode === "simple"}
                    onChange={() => setPreviewMode("simple")}
                  />
                  Simple
                </label>
                <label>
                  <input
                    type="radio"
                    name="landing-mode"
                    value="learn"
                    checked={previewMode === "learn"}
                    onChange={() => setPreviewMode("learn")}
                  />
                  Learn
                </label>
              </div>
            </div>

            <div className="workbench__body">
              <div className="workbench__row">
                <span className="chip chip--amber">Leakage guard</span>
                <span className="workbench__text">
                  {previewMode === "simple"
                    ? "Flagged Id because every row has a different number."
                    : "Id: unique_pct 100%, dropped via StepTransformer(DropColumnsStep)."}
                </span>
              </div>

              <div className="workbench__row">
                <span className="chip chip--cool">Recipe step</span>
                <span className="workbench__text">
                  {previewMode === "simple"
                    ? "Added petal length divided by petal width to sharpen species separation."
                    : "derive(PetalLengthCm / PetalWidthCm): +0.0138 on 3-fold CV f1_macro."}
                </span>
              </div>

              {previewMode === "learn" && (
                <pre className="workbench__code">
                  <code>
                    {`Pipeline([("drop", DropColumns(["Id"])), ("derive", ArithmeticDivide("PetalLengthCm", "PetalWidthCm")), ("model", RandomForestClassifier(class_weight="balanced"))])`}
                  </code>
                </pre>
              )}

              <div className="workbench__score">
                <div>
                  <span className="workbench__label">
                    {previewMode === "simple" ? "Top model: RandomForest" : "RandomForest (5-fold CV macro F1)"}
                  </span>
                  <div className="reading workbench__reading">
                    <span className="measured measured--ink">0.967</span>
                  </div>
                </div>
                <span className="chip chip--ok">
                  {previewMode === "simple" ? "Correct 97% of the time" : "Folds: 0.97 / 0.97 / 0.93 / 0.97 / 1.00"}
                </span>
              </div>
            </div>
          </div>
        </section>

        <section id="workflow" className="region" aria-labelledby="workflow-head">
          <div className="region__head">
            <h2 id="workflow-head">From raw CSV to runnable artifact</h2>
            <p>One pipeline compiles your cleaning steps and trained estimator together so inference never drifts.</p>
          </div>
          <div className="panels workflow-grid">
            {WORKFLOW_STEPS.map((step, index) => {
              const Icon = step.icon;
              return (
                <motion.article
                  key={step.title}
                  className="workflow-card"
                  initial={{ opacity: 0, y: 8 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.2 }}
                  transition={{ duration: 0.22, delay: index * 0.04 }}
                >
                  <div className="workflow-card__top">
                    <Icon size={17} aria-hidden="true" className="workflow-card__icon" />
                    <h3>{step.title}</h3>
                  </div>
                  <p>{step.detail}</p>
                </motion.article>
              );
            })}
          </div>
        </section>

        <section id="architecture" className="region" aria-labelledby="arch-head">
          <div className="region__head">
            <h2 id="arch-head">Three-tier system architecture</h2>
            <p>Python owns scikit-learn, Node owns concurrent SSE and Better Auth, and Redis coordinates jobs across languages.</p>
          </div>

          <ArchitectureDiagram />

          <div className="panels guarantees-grid gap-above">
            <div className="guarantee-cell">
              <div className="workflow-card__top">
                <ShieldCheck size={17} aria-hidden="true" className="workflow-card__icon" />
                <h3>Safe GenAI recipes</h3>
              </div>
              <p>
                LLM suggestions emit strict JSON validated against Pydantic and compiled into sklearn pipelines. No arbitrary code runs on your data.
              </p>
            </div>
            <div className="guarantee-cell">
              <div className="workflow-card__top">
                <Layers size={17} aria-hidden="true" className="workflow-card__icon" />
                <h3>Resumable SSE streams</h3>
              </div>
              <p>
                Python workers append run events to Redis Streams; the BFF replays missed entries via Last-Event-ID if your tab refreshes mid-run.
              </p>
            </div>
            <div className="guarantee-cell">
              <div className="workflow-card__top">
                <Code2 size={17} aria-hidden="true" className="workflow-card__icon" />
                <h3>Zero-drift export</h3>
              </div>
              <p>
                Every export pairs the fitted .joblib pipeline with predict.py, a documented Jupyter notebook, requirements.txt, and a Dockerfile.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <div className="container landing-footer__inner">
          <div>
            <span className="wordmark wordmark--hero">
              <KortexMark size={26} />
              <span>Kortex</span>
            </span>
            <p>Human-in-the-loop AutoML built with Next.js, Express, BullMQ, and scikit-learn.</p>
          </div>
          <nav className="landing-footer__links" aria-label="Footer">
            <Link href="/s/demo">Sample run</Link>
            <Link href="/sign-in">Sign in</Link>
            <Link href="/projects">Workspace</Link>
          </nav>
        </div>
      </footer>
    </div>
  );
}
