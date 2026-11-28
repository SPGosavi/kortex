"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";

import { api } from "./api";
import type { DataSource, DataSourceSummary, Project, Sample } from "./types";

export const keys = {
  projects: ["projects"] as const,
  project: (id: string) => ["project", id] as const,
  sources: (projectId: string) => ["sources", projectId] as const,
  source: (id: string) => ["source", id] as const,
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
