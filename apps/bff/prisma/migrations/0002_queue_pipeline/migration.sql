-- CreateEnum
CREATE TYPE "DataSourceStatus" AS ENUM ('PROFILING', 'READY', 'FAILED');

-- AlterTable
ALTER TABLE "DataSource" ADD COLUMN     "error" TEXT,
ADD COLUMN     "filename" TEXT,
ADD COLUMN     "leakageWarnings" JSONB,
ADD COLUMN     "sheetName" TEXT,
ADD COLUMN     "status" "DataSourceStatus" NOT NULL DEFAULT 'PROFILING',
ADD COLUMN     "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
ALTER COLUMN "rowCount" DROP NOT NULL,
ALTER COLUMN "columnCount" DROP NOT NULL,
ALTER COLUMN "profile" DROP NOT NULL;

-- AlterTable
ALTER TABLE "TrainingRun" ADD COLUMN     "classLabels" JSONB,
ADD COLUMN     "cvFolds" INTEGER NOT NULL DEFAULT 5,
ADD COLUMN     "error" TEXT,
ADD COLUMN     "featureImportance" JSONB,
ADD COLUMN     "featureNames" JSONB,
ADD COLUMN     "finishedAt" TIMESTAMP(3),
ADD COLUMN     "recommendedModel" TEXT,
ADD COLUMN     "startedAt" TIMESTAMP(3),
ALTER COLUMN "problemType" DROP NOT NULL,
ALTER COLUMN "primaryMetric" DROP NOT NULL;

-- AlterTable
ALTER TABLE "ModelCandidate" ADD COLUMN     "error" TEXT,
ADD COLUMN     "isRecommended" BOOLEAN NOT NULL DEFAULT false,
ADD COLUMN     "primaryScore" DOUBLE PRECISION,
ADD COLUMN     "rank" INTEGER NOT NULL DEFAULT 0,
ADD COLUMN     "status" TEXT NOT NULL DEFAULT 'done',
ALTER COLUMN "artifactKey" DROP NOT NULL;

-- CreateIndex
CREATE INDEX "DataSource_status_idx" ON "DataSource"("status");

-- CreateIndex
CREATE INDEX "TrainingRun_status_idx" ON "TrainingRun"("status");

-- CreateIndex
CREATE UNIQUE INDEX "ModelCandidate_runId_algorithm_key" ON "ModelCandidate"("runId", "algorithm");
