% --- Load the labeled image volume and the original image ---
file1 = "S3_T4";
% Final_Label = tiffreadVolume("50pg_cdh2+CAAX-mCherry_mRNAinj_DAPI_N-Cad-488_mCherry_568_Ecad-638_7ss_E5-1_Rescaled_generic_light_sheet_3D_unet_generic_light_sheet_3D_unet_GASP_1.tiff");
Final_Label = tiffreadVolume(strcat(file1, "-1_Smoothed_Rescaled_generic_light_sheet_3D_unet_GASP_1.tiff"));
% Final_Label = tiffreadVolume(strcat("CellsPlusExtracellular.tif"));
file = strcat(file1, "-1_Smoothed_Rescaled_generic_light_sheet_3D_unet_0.tiff");
% file = strcat("50pg_cdh2+CAAX-mCherry_mRNAinj_DAPI_N-Cad-488_mCherry_568_Ecad-638_7ss_E5-1_Rescaled_generic_light_sheet_3D_unet_generic_light_sheet_3D_unet_0.tiff");
I = tiffreadVolume(file);
dataFile  = strcat(file1, "_Cell_and_Extracellular_Properties.mat");


% Pixel sizes
xy_pixel = 0.2959;
z_pixel  = 0.8; 
voxelSize = (xy_pixel)^2 * z_pixel;

% --- Load nuclear coordinates ---
nuclei = readtable(strcat(file1,'-Spot.csv')); % Columns [x, y, z]
nuclearCoordinates_um = table2array(nuclei(3:end, 7:9));
nuclearCoordinates = zeros(size(nuclearCoordinates_um));

% Convert nuclear coordinates from microns to pixels
nuclearCoordinates(:, 1) = nuclearCoordinates_um(:, 1) / xy_pixel;
nuclearCoordinates(:, 2) = nuclearCoordinates_um(:, 2) / xy_pixel;
nuclearCoordinates(:, 3) = nuclearCoordinates_um(:, 3) / z_pixel;

% --- Extract properties of all labels (include voxel lists) ---
statsAll = regionprops3(Final_Label, ...
    'Volume', 'SurfaceArea', 'Centroid', 'PrincipalAxisLength', 'VoxelIdxList');

% Add label IDs for safe indexing
statsAll.Label = (1:height(statsAll))';

% Exclude rows with zero volume
statsAll = statsAll(statsAll.Volume > 0, :);

% --- Identify all labels containing nuclei (cells) ---
labelMap = Final_Label;
nucLabels = [];

for k = 1:size(nuclearCoordinates,1)
    x = round(nuclearCoordinates(k,1));
    y = round(nuclearCoordinates(k,2));
    z = round(nuclearCoordinates(k,3));

    if x>0 && x<=size(labelMap,2) && ...
       y>0 && y<=size(labelMap,1) && ...
       z>0 && z<=size(labelMap,3)

        thisLabel = labelMap(y,x,z);
        if thisLabel > 0
            nucLabels(end+1) = thisLabel;
        end
    end
end

uniqueNucLabels = unique(nucLabels);

% --- Compute cell properties ---
cellStats = statsAll(ismember(statsAll.Label, uniqueNucLabels), :);

CellProperties = struct();
CellProperties.Volumes = cellStats.Volume * voxelSize;
CellProperties.SurfaceAreas = cellStats.SurfaceArea * xy_pixel^2;
CellProperties.Centroids = cellStats.Centroid;
CellProperties.PrincipalAxisLengths = cellStats.PrincipalAxisLength;
CellProperties.VolSurfAreaRatio = CellProperties.Volumes ./ CellProperties.SurfaceAreas;
CellProperties.Ellipticity = (cellStats.PrincipalAxisLength(:,1) - ...
                              cellStats.PrincipalAxisLength(:,3)) ./ ...
                              cellStats.PrincipalAxisLength(:,1);
CellProperties.LongestAxis = cellStats.PrincipalAxisLength(:,1) * xy_pixel;
CellProperties.Elongation = CellProperties.LongestAxis ./ ...
    ((cellStats.PrincipalAxisLength(:,2) .* cellStats.PrincipalAxisLength(:,3)) / 2);

% --- Interactive selection of extracellular spaces ---
volumeThreshold = 10000; 
filteredStats = statsAll(statsAll.Volume < volumeThreshold, :);
% 
selectedLabels = [];
% figure;
% hold on;
% for i = 1:size(I,3)
%     imshow(imadjust(I(:,:,i)));
%     hold on;
% 
%     sliceCentroids = filteredStats.Centroid(ceil(filteredStats.Centroid(:,3))==i,:);
%     plot(sliceCentroids(:,1), sliceCentroids(:,2), 'ro');
% 
%     title(['Slice ', num2str(i), ' - Click on extracellular spaces. Press Enter when done with this slice.']);
%     [x, y] = ginput;
% 
%     for j = 1:length(x)
%         distances = sqrt((sliceCentroids(:,1)-x(j)).^2 + (sliceCentroids(:,2)-y(j)).^2);
%         [~, minIndex] = min(distances);
%         selectedLabel = Final_Label(round(sliceCentroids(minIndex,2)), ...
%                                     round(sliceCentroids(minIndex,1)), i);
%         selectedLabels(end+1) = selectedLabel;
%     end
%     hold off;
% end
% 
selectedLabels = unique(selectedLabels);

% --- Ensure extracellular selections don’t overlap with nuclei ---
extracellularLabels = setdiff(selectedLabels, uniqueNucLabels);
extracellularStats = statsAll(ismember(statsAll.Label, extracellularLabels), :);

ExtracellularProperties = struct();
ExtracellularProperties.Volumes = extracellularStats.Volume * voxelSize;
ExtracellularProperties.SurfaceAreas = extracellularStats.SurfaceArea * xy_pixel^2;
ExtracellularProperties.Centroids = extracellularStats.Centroid;
ExtracellularProperties.PrincipalAxisLengths = extracellularStats.PrincipalAxisLength;
ExtracellularProperties.VolSurfAreaRatio = ExtracellularProperties.Volumes ./ ExtracellularProperties.SurfaceAreas;
ExtracellularProperties.Ellipticity = (extracellularStats.PrincipalAxisLength(:,1) - ...
                                       extracellularStats.PrincipalAxisLength(:,3)) ./ ...
                                       extracellularStats.PrincipalAxisLength(:,1);
ExtracellularProperties.LongestAxis = extracellularStats.PrincipalAxisLength(:,1) * xy_pixel;
ExtracellularProperties.Elongation = ExtracellularProperties.LongestAxis ./ ...
    ((extracellularStats.PrincipalAxisLength(:,2) .* extracellularStats.PrincipalAxisLength(:,3)) / 2);

% --- Identify boundary cells using 3D convex hull ---
allCellCentroids = CellProperties.Centroids;

if size(allCellCentroids,1) >= 4
    K = boundary(allCellCentroids,0.5); % shrink factor 0.5
    boundaryCellIdx = unique(K(:));
    boundaryCellLabels = uniqueNucLabels(boundaryCellIdx);
else
    boundaryCellLabels = [];
end

% Split core vs boundary
isBoundary = ismember(uniqueNucLabels, boundaryCellLabels);
coreCellCentroids = CellProperties.Centroids(~isBoundary, :);
boundaryCellCentroids = CellProperties.Centroids(isBoundary, :);

coreCellVolumes = CellProperties.Volumes(~isBoundary);

% % --- Compute extracellular volume fraction (bulk only, no boundary cells) ---
totalCoreVol = sum(coreCellVolumes);
totalCellVol = sum(CellProperties.Volumes);
totalExtracellVol = sum(ExtracellularProperties.Volumes);

bulkExtracellFraction = totalExtracellVol / (totalCoreVol + totalExtracellVol);
bulkCellFraction = totalCoreVol / (totalCoreVol + totalExtracellVol);

totalExtracellFraction = totalExtracellVol / (totalCellVol + totalExtracellVol);


% --- Save results ---
save(fullfile(cd, strcat('Cell_and_Extracellular_Properties_1.mat')), ...
    'CellProperties','ExtracellularProperties','bulkExtracellFraction','bulkCellFraction','boundaryCellLabels', 'totalExtracellFraction');


% --- Visualization ---
disp(['Unique labels with nuclei: ', num2str(numel(uniqueNucLabels))]);
disp(['Boundary cells detected: ', num2str(numel(boundaryCellLabels))]);
% disp(['Number of interactively selected extracellular spaces: ', num2str(numel(extracellularLabels))]);
disp(['Bulk extracellular volume fraction: ', num2str(bulkExtracellFraction)]);
disp(['Total extracellular volume fraction: ', num2str(totalExtracellFraction)]);

figure;
histogram(ExtracellularProperties.Volumes, 100);
title('Valid Extracellular Volumes');
xlabel('Volume (\mum^3)');
ylabel('Count');

figure;
scatter3(ExtracellularProperties.Centroids(:,1),ExtracellularProperties.Centroids(:,2),ExtracellularProperties.Centroids(:,3), ...
         40, 'b', 'filled', 'DisplayName','Extracellular spaces'); 
hold on;
scatter3(coreCellCentroids(:,1),coreCellCentroids(:,2),coreCellCentroids(:,3), ...
         40, 'g', 'filled', 'DisplayName','Core cells');
scatter3(boundaryCellCentroids(:,1),boundaryCellCentroids(:,2),boundaryCellCentroids(:,3), ...
         40, 'r', 'filled', 'DisplayName','Boundary cells');
xlabel('X'); ylabel('Y'); zlabel('Z');
title('3D Scatter: Core Cells, Boundary Cells, and Extracellular Spaces');
legend('show');
grid on; axis equal;
