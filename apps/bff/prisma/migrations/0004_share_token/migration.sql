-- AlterTable
ALTER TABLE "TrainingRun" ADD COLUMN     "shareToken" TEXT;

-- CreateIndex
CREATE UNIQUE INDEX "TrainingRun_shareToken_key" ON "TrainingRun"("shareToken");
