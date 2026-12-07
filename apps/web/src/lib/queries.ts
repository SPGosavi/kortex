"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";

import { api } from "./api";
import type {
  CreateRunInput,
  DataSource,
  DataSourceSummary,
  DatasetExploreResponse,
  DatasetPreviewResponse,
  ExportResponse,
  PredictResponse,
  Project,
  Sample,
  SharedRun,
  TrainingRun,
  AutoFeaturesResponse,
} from "./types";

export const keys = {
  projects: ["projects"] as const,
  project: (id: string) => ["project", id] as const,
  sources: (projectId: string) => ["sources", projectId] as const,
  source: (id: string) => ["source", id] as const,
  runs: (projectId: string) => ["runs", projectId] as const,
  run: (id: string) => ["run", id] as const,
  sharedRun: (token: string) => ["shared-run", token] as const,
  samples: ["samples"] as const,
};

export const useProjects = () =>
  useQuery({ queryKey: keys.projects, queryFn: () => api.get<Project[]>("/projects") });

export const useProject = (id: string) =>
  useQuery({
    queryKey: keys.project(id),
    queryFn: () => api.get<Project>(`/projects/${id}`),
    enabled: Boolean(id),
  });

export const useSamples = () =>
  useQuery({ queryKey: keys.samples, queryFn: () => api.get<Sample[]>("/samples"), staleTime: Infinity });

/** Polls while anything is still being profiled. */
export const useDataSources = (projectId: string) =>
  useQuery({
    queryKey: keys.sources(projectId),
    queryFn: () => api.get<DataSourceSummary[]>(`/projects/${projectId}/data-sources`),
    refetchInterval: (q) => (q.state.data?.some((d) => d.status === "PROFILING") ? 2000 : false),
  });

export const useDataSource = (id: string) =>
  useQuery({
    queryKey: keys.source(id),
    queryFn: () => api.get<DataSource>(`/data-sources/${id}`),
    refetchInterval: (q) => (q.state.data?.status === "PROFILING" ? 2000 : false),
  });

export function useCreateProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => api.post<Project>("/projects", { name }),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.projects }),
  });
}

export function useAddSample(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (sample: string) => api.post<DataSourceSummary>(`/projects/${projectId}/samples`, { sample }),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.sources(projectId) }),
  });
}

/** One click from nothing: a project named after the sample, with the sample in it. */
export function useStartFromSample() {
  const qc = useQueryClient();
  const router = useRouter();
  return useMutation({
    mutationFn: async (sample: Sample) => {
      const project = await api.post<Project>("/projects", { name: sample.name });
      await api.post<DataSourceSummary>(`/projects/${project.id}/samples`, { sample: sample.id });
      return project;
    },
    onSuccess: (project) => {
      void qc.invalidateQueries({ queryKey: keys.projects });
      router.push(`/projects/${project.id}`);
    },
  });
}

export const useProjectRuns = (projectId: string) =>
  useQuery({
    queryKey: keys.runs(projectId),
    queryFn: () => api.get<TrainingRun[]>(`/projects/${projectId}/runs`),
    enabled: Boolean(projectId),
  });

export const useRun = (runId: string, fastPoll = false) =>
  useQuery({
    queryKey: keys.run(runId),
    queryFn: () => api.get<TrainingRun>(`/runs/${runId}`),
    enabled: Boolean(runId),
    refetchInterval: (q) => {
      const status = q.state.data?.status;
      if (status === "QUEUED" || status === "RUNNING") {
        return fastPoll ? 400 : 3000;
      }
      return false;
    },
  });

export function useStartRun(dataSourceId: string) {
  const qc = useQueryClient();
  const router = useRouter();
  return useMutation({
    mutationFn: (input: CreateRunInput) => api.post<TrainingRun>(`/data-sources/${dataSourceId}/runs`, input),
    onSuccess: (run) => {
      void qc.invalidateQueries({ queryKey: keys.runs(run.projectId) });
      router.push(`/runs/${run.id}`);
    },
  });
}

export function useCancelRun(runId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.post<{ id: string; cancelRequested: boolean }>(`/runs/${runId}/cancel`),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.run(runId) }),
  });
}

export function useSelectCandidate(runId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (candidateId: string) =>
      api.post<{ runId: string; selectedCandidateId: string }>(`/runs/${runId}/candidates/${candidateId}/select`),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.run(runId) }),
  });
}

export function usePredict(runId: string) {
  return useMutation({
    mutationFn: (body: { candidateId?: string; rows: Record<string, unknown>[] }) =>
      api.post<PredictResponse>(`/runs/${runId}/predict`, body),
  });
}

export function useExportBundle(runId: string) {
  return useMutation({
    mutationFn: (candidateId?: string) => api.post<ExportResponse>(`/runs/${runId}/export`, { candidateId }),
  });
}

export function useDatasetPreview(dataSourceId: string) {
  return useMutation({
    mutationFn: (body: { recipe?: { schema_version: 1; steps: Record<string, unknown>[] }; limit?: number }) =>
      api.post<DatasetPreviewResponse>(`/data-sources/${dataSourceId}/preview`, body),
  });
}

export function useDatasetExplore(dataSourceId: string) {
  return useMutation({
    mutationFn: (body: { targetColumn?: string; recipe?: { schema_version: 1; steps: Record<string, unknown>[] } }) =>
      api.post<DatasetExploreResponse>(`/data-sources/${dataSourceId}/explore`, body),
  });
}

export function useAutoFeatures(dataSourceId: string) {
  return useMutation({
    mutationFn: (body: {
      targetColumn: string;
      recipe?: { schema_version: 1; steps: Record<string, unknown>[] };
      cvFolds?: number;
      maxFeatures?: number;
    }) => api.post<AutoFeaturesResponse>(`/data-sources/${dataSourceId}/auto-features`, body),
  });
}

export function useImportUrl(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { url: string; tableIndex?: number }) =>
      api.post<DataSourceSummary>(`/projects/${projectId}/import-url`, body),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.sources(projectId) }),
  });
}

export function useShareRun(runId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.post<{ shareToken: string; path: string }>(`/runs/${runId}/share`),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.run(runId) }),
  });
}

export function useRevokeShareRun(runId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.delete<{ ok: boolean }>(`/runs/${runId}/share`),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.run(runId) }),
  });
}

export const useSharedRun = (token: string) =>
  useQuery({
    queryKey: keys.sharedRun(token),
    queryFn: () => api.get<SharedRun>(`/shared/${encodeURIComponent(token)}`),
    enabled: Boolean(token),
  });
